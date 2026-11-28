"""Static verification graph. Lane 0 reads the cache before lane 1 updates it."""
from functools import lru_cache
import torch
import torch.distributed as dist
import r7_model as g
import r6_model as m
import extra
from pathlib import Path

def arguments(block,pos,token):
    a=block.attn
    ratio=a.compress_ratio
    idx,direct,slot,st,phase,dst=g.metadata(pos,a.window_size,ratio,a.kv_cache.shape[1])
    c,s,inv=m.tables(a.freqs_cis,pos,token.device)
    trigger=bool(ratio and (pos+1)%ratio==0)
    ac,asi,_=m.tables(a.freqs_cis,pos+1-ratio,token.device) if trigger else (c,s,inv)
    if not hasattr(block,'_r13_fixed_args'):
        gate,sh=block.ffn.gate,block.ffn.shared_experts
        def fixed(*values):
            return tuple(g.param(v) if isinstance(v,torch.nn.Parameter) else v for v in values)
        compressor=()
        if ratio:
            cp=a.compressor
            compressor=fixed(cp.wkv.weight,cp.wgate.weight,cp.ape,cp.norm.weight)
        block._r13_fixed_args=(
            fixed(block.hc_attn_fn,block.hc_attn_scale,block.hc_attn_base),
            fixed(block.attn_norm.weight,a.wq_a.weight,a.q_norm.weight,a.wq_b.weight,a.wkv.weight,a.kv_norm.weight),
            fixed(a.attn_sink,a.wo_a.weight,a.wo_b.weight),compressor,
            fixed(block.hc_ffn_fn,block.hc_ffn_scale,block.hc_ffn_base,block.ffn_norm.weight,
                  gate.weight,sh._fused_w13,sh.w2.weight,sh.swiglu_limit,gate.hash,
                  gate.tid2eid if gate.hash else gate.bias),
            (gate.topk,gate.route_scale))
    hc,pre,post,weights,ff,ff_tail=block._r13_fixed_args
    cm=(*weights[:3],a.compressor.kv_state,a.compressor.score_state,weights[3]) if ratio else ()
    att=(*hc,(*pre,c,s),(post[0],c,inv,*post[1:]),a.kv_cache,idx,direct,slot,
         ratio,trigger,cm,(st,phase,dst),ac,asi)
    return att,(*ff,token,*ff_tail)

def backup(att):
    cache,slot,ratio,trigger,cm,(st,phase,dst)=att[5],att[8],att[9],att[10],att[11],att[12]
    result=(cache.index_select(1,slot),)
    if ratio:
        ks,ss=cm[3:5]
        result+=(ks.index_select(1,st),ss.index_select(1,st))
        if trigger:
            result+=(cache.index_select(1,dst),)
            if ratio==4:result+=(ks[:,:4].clone(),ss[:,:4].clone())
    return result

def undo(att,saved):
    cache,slot,ratio,trigger,cm,(st,phase,dst)=att[5],att[8],att[9],att[10],att[11],att[12]
    g.store(cache,slot,saved[0])
    if ratio:
        ks,ss=cm[3:5]
        g.store(ks,st,saved[1]);g.store(ss,st,saved[2])
        if trigger:
            g.store(cache,dst,saved[3])
            if ratio==4:
                ks[:,:4].copy_(saved[4]);ss[:,:4].copy_(saved[5])

def pair_graph(prev,cross,att0,ff0,att1,ff1,packed):
    if cross:
        routed=prev[0].float()
        dist.all_reduce(routed,group=g.att_pg)
        x0=g.merge(routed[:1].to(prev[0].dtype),*prev[1])
        x1=g.merge(routed[1:].to(prev[0].dtype),*prev[2])
    else:x0,x1=prev
    p0,po0,co0=g.attention(x0,*att0)
    saved=backup(att1)
    p1,po1,co1=g.attention(x1,*att1)
    both=torch.cat((p0,p1),0)
    dist.all_reduce(both,group=g.att_pg)
    a=g.ffn(both[:1],x0,po0,co0,*ff0)
    b=g.ffn(both[1:],x1,po1,co1,*ff1)
    ids=torch.cat((a[5],b[5]))
    w=torch.cat((a[6],b[6]))
    flat=torch.cat((a[0],b[0]))
    if packed:flat=torch.cat((flat.float(),ids.float(),w.float()),1)
    return flat,ids,w,a[1:5],b[1:5],saved

def finish(prev):
    routed=prev[0].float()
    dist.all_reduce(routed,group=g.att_pg)
    return torch.cat((g.merge(routed[:1].to(prev[0].dtype),*prev[1]),g.merge(routed[1:].to(prev[0].dtype),*prev[2])),1)

def pair_routed(bank,x):
    if not hasattr(bank,'_pair_buf'):
        torch.ops.load_library(str(Path(__file__).with_name('pair13.so')))
        def cpu(n,t,pin=False):return torch.empty((2,n),dtype=t,device='cpu',pin_memory=pin)
        bank._pair_buf=(cpu(4108,torch.float32,True),cpu(4096,torch.float32),cpu(2048,torch.float32),cpu(4096,torch.float16,True),torch.empty((2,4096),device=x.device,dtype=torch.float16),torch.zeros((2,4096),device=x.device,dtype=torch.float16))
        assert bank.o13.count_nonzero().item()==0 and bank.o2.count_nonzero().item()==0
    return torch.ops.r13.pair(x,bank.w13,bank.s13,bank.w2,bank.s2,*bank._pair_buf,bank.expert_start,float(bank.swiglu_limit))

def forward_pair(layers,x,pos,tokens,compiled):
    journal=[]
    prev=tuple(x.split(1,1))
    for i,block in enumerate(layers):
        args0=arguments(block,pos,tokens[:,:1])
        args1=arguments(block,pos+1,tokens[:,1:])
        resident=block.layer_id in extra.resident
        fn=g.compiled(pair_graph) if compiled else pair_graph
        flat,ids,w,a,b,saved=fn(prev,i>0,*args0,*args1,not resident)
        bank=block.ffn.experts
        if resident:
            routed=torch.cat([extra.expert(bank,flat[j:j+1],ids[j:j+1],w[j:j+1]) for j in range(2)])
        else:routed=pair_routed(bank,flat)
        prev=(routed,a,b)
        journal.append((args1[0],saved))
    return (g.compiled(finish) if compiled else finish)(prev),journal

