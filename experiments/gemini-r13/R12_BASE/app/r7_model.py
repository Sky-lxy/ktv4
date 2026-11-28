import functools
import torch
import torch.nn.functional as F
import torch_npu
import r6_model as m
from d_ref import sinkhorn
from legacy_indices import window_cpu,compressed_cpu
from torch.overrides import _get_current_function_mode,_pop_mode_temporarily
from torch.utils._device import DeviceContext

sum32=False
active=False
cross=False
low=False
hbm=False
import extra,direct9
main_direct=False
pack=False
one=False
att_pg=moe_pg=None
def merged_attention(prev,*args):
    hidden=merge(*prev)
    return (*attention(hidden,*args),hidden)
def all_one(prev,cross_input,att_args,ffn_args,packed=False):
    if cross_input:
        reduced=prev[0].float() if sum32 else prev[0].clone()
        torch.distributed.all_reduce(reduced,group=att_pg)
        hidden=merge(reduced.to(prev[0].dtype) if sum32 else reduced,*prev[1:])
    else:hidden=prev
    out,po,co=attention(hidden,*att_args)
    torch.distributed.all_reduce(out,group=att_pg)
    flat,v,y,po,co,ids,w=ffn(out,hidden,po,co,*ffn_args)
    if packed:
        # Expert IDs are in [0,255] and convert to fp32 exactly.
        flat=torch.cat((flat.float(),ids.float(),w.float()),dim=1)
    return flat,v,y,po,co,ids,w
def observed_one(prev,cross_input,att_args,ffn_args,packed=False):
    if cross_input:
        reduced=prev[0].float() if sum32 else prev[0].clone()
        torch.distributed.all_reduce(reduced,group=att_pg)
        hidden=merge(reduced.to(prev[0].dtype) if sum32 else reduced,*prev[1:])
    else:hidden=prev
    out,po,co=attention(hidden,*att_args)
    torch.distributed.all_reduce(out,group=att_pg)
    flat,v,y,po,co,ids,w=ffn(out,hidden,po,co,*ffn_args)
    if packed:
        # Expert IDs are in [0,255] and convert to fp32 exactly.
        flat=torch.cat((flat.float(),ids.float(),w.float()),dim=1)
    return flat,v,y,po,co,ids,w,hidden
@functools.lru_cache(4096)
def metadata(pos,win,ratio,capacity):
    idx=window_cpu(win,1,1,pos)
    if ratio:idx=torch.cat((idx,compressed_cpu(ratio,1,1,pos,win)),-1)
    direct=capacity<=idx.shape[-1]
    if direct:idx=idx[...,:capacity]
    elif idx.shape[-1]<192:idx=F.pad(idx,(0,192-idx.shape[-1]),value=-1)
    def slot(i):return torch.tensor([i],device='cpu',dtype=torch.int32).npu()
    return idx.npu(),direct,slot(pos%win),slot(pos%ratio+(ratio if ratio==4 else 0)) if ratio else None,slot(pos%ratio) if ratio else None,slot(win+pos//ratio) if ratio else None

def store(state,slot,value):
    torch_npu.scatter_update_(state,slot,value,1)

def attention(x,hcf,scale,base,pre_args,post_args,cache,idx,direct,slot,ratio,trigger,cm,cs,ac,asi):
    pre,po,co=sinkhorn(m.hc_proj(x,hcf),scale,base)
    hidden,_,q,k=m.prekv(x,pre,*pre_args)
    store(cache,slot,k)
    if ratio:
        wk,wg,ape,ks,ss,nw=cm
        st,phase,dst=cs
        value=F.linear(hidden.float(),wk)
        score=F.linear(hidden.float(),wg)+ape.index_select(0,phase).unsqueeze(0)
        store(ks,st,value);store(ss,st,score)
        if trigger:
            if ratio==4:
                kv=torch.cat((ks[:,:4,:512],ks[:,4:,512:]),1)
                scores=torch.cat((ss[:,:4,:512],ss[:,4:,512:]),1)
            else:kv,scores=ks,ss
            pooled=(kv*scores.softmax(1)).sum(1,keepdim=True)
            if ratio==4:
                ks[:,:4].copy_(ks[:,4:]);ss[:,:4].copy_(ss[:,4:])
            pooled=m.rotate(m.norm(pooled.to(x.dtype),nw),ac,asi)
            store(cache,dst,pooled)
    selection=cache.unsqueeze(1) if direct else cache[0,idx.clamp(min=0).long()]
    partial=m.postkv(q,selection,post_args[0],idx>=0,*post_args[1:])
    return partial,po,co

def ffn(partial,x,po,co,hcf,scale,base,nw,gw,fused,down,limit,hashgate,table,tokens,topk,route_scale):
    y,mixes=m.post_proj(partial,x,po,co,hcf)
    pre,po,co=sinkhorn(mixes,scale,base)
    flat,scores,shared=m.gate_shared(y,pre,nw,gw,fused,down,limit)
    probs=(scores.clamp(min=0)+torch.log1p(torch.exp(-scores.abs()))).sqrt()
    ids=table[tokens.flatten()] if hashgate else (probs+table).topk(topk,-1).indices
    weight=probs.gather(1,ids)
    return flat,shared,y,po,co,ids,weight/weight.sum(-1,keepdim=True)*route_scale

def merge(routed,sh,y,po,co):
    return m.merge(routed,sh,y,po,co)

@functools.lru_cache(None)
def compiled(fn):
    import torchair
    from torchair.configs.compiler_config import CompilerConfig
    cfg=CompilerConfig()
    cfg.experimental_config.frozen_parameter=True
    cfg.experimental_config.keep_inference_input_mutations=True
    return torch.compile(fn,dynamic=False,fullgraph=True,backend=torchair.get_npu_backend(compiler_config=cfg))

@functools.lru_cache(4096)
def param(v):return v.detach()
def dispatch(block,x,pos,tokens):
    if not active or not pos or (not isinstance(x,tuple) and x.shape[:2]!=(1,1)):return original(block,x,pos,tokens)
    a=block.attn
    indexer=getattr(a,'indexer',None)
    if indexer is not None and indexer.use_learned:raise RuntimeError('learned Indexer requires its own state graph')
    r=a.compress_ratio
    idx,direct,slot,st,phase,dst=metadata(pos,a.window_size,r,a.kv_cache.shape[1])
    c,s,inv=m.tables(a.freqs_cis,pos,tokens.device)
    trigger=bool(r and (pos+1)%r==0)
    cm=()
    if r:
        cp=a.compressor
        cm=(param(cp.wkv.weight),param(cp.wgate.weight),param(cp.ape),cp.kv_state,cp.score_state,param(cp.norm.weight))
    ac,asi,_=m.tables(a.freqs_cis,pos+1-r,tokens.device) if trigger else (c,s,inv)
    if not hasattr(block,'_r12static'):
        g=block.ffn.gate;sh=block.ffn.shared_experts
        block._r12static=(tuple(param(z) for z in (block.attn_norm.weight,a.wq_a.weight,a.q_norm.weight,a.wq_b.weight,a.wkv.weight,a.kv_norm.weight)),
            (param(block.hc_ffn_fn),param(block.hc_ffn_scale),param(block.hc_ffn_base),param(block.ffn_norm.weight),param(g.weight),sh._fused_w13.detach(),param(sh.w2.weight),sh.swiglu_limit,g.hash,param(g.tid2eid if g.hash else g.bias)))
    pre_args=block._r12static[0]+(c,s)
    post_args=(param(a.attn_sink),c,inv,param(a.wo_a.weight),param(a.wo_b.weight))
    gate=block.ffn.gate;sh=block.ffn.shared_experts
    def do():
        att_args=(param(block.hc_attn_fn),param(block.hc_attn_scale),param(block.hc_attn_base),pre_args,post_args,a.kv_cache,idx,direct,slot,r,trigger,cm,(st,phase,dst),ac,asi)
        ffn_args=block._r12static[1]+(tokens,gate.topk,gate.route_scale)
        diag=False
        prestate=None
        if one:
            import trace11
            if trace11.active and trace11.key.startswith('localcheck'):
                import os,sameinput
                diag=sameinput.selected(trace11.key,block.layer_id)
                if diag:prestate=sameinput.snapshot(att_args)
            if trace11.active:
                flat,v,y,po,co,ids,w,actual=compiled(observed_one)(x,isinstance(x,tuple),att_args,ffn_args,pack and block.layer_id>=hbm_count)
                if block.layer_id:trace11.save(block.layer_id-1,actual)
            else:
                flat,v,y,po,co,ids,w= (functools.partial(direct9.wrapper(all_one),block.layer_id) if main_direct else compiled(all_one))(x,isinstance(x,tuple),att_args,ffn_args,pack and block.layer_id>=(9 if extra.mode else hbm_count))
        else:
            if isinstance(x,tuple):
                out,po,co,hidden=compiled(merged_attention)(x,*att_args)
            else:
                hidden=x
                out,po,co=compiled(attention)(hidden,*att_args)
            torch.distributed.all_reduce(out)
            flat,v,y,po,co,ids,w=(extra.direct(ffn) if low else compiled(ffn))(out,hidden,po,co,*ffn_args)
        bank=block.ffn.experts
        bank._packed_input=pack and block.layer_id>=(9 if extra.mode else hbm_count)
        routed=extra.expert(bank,flat,ids,w) if hbm and block.layer_id<(9 if extra.mode else hbm_count) else bank(flat,ids,w)
        if diag:
            import sameinput
            sameinput.run(block,flat,ids,w,routed,y,actual,prestate,trace11.key,v,po,co,ffn_args)
        if block.layer_id==42:
            if sum32:
                wide=routed.float()
                torch.distributed.all_reduce(wide,group=att_pg)
                routed=wide.to(routed.dtype)
            else:torch.distributed.all_reduce(routed,group=att_pg)
        if cross and block.layer_id < 42:return routed,v,y,po,co
        return (extra.direct(merge) if low else compiled(merge))(routed,v,y,po,co)
    if isinstance(_get_current_function_mode(),DeviceContext):
        with _pop_mode_temporarily():return do()
    return do()

def install():
    global original
    original=m.dispatch
    m.dispatch=dispatch
    torch._dynamo.config.recompile_limit=64

