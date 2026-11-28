"""One extra diagnostic request only. No writes to live KV/compressor caches."""
import json,os
from pathlib import Path
import torch
import numpy as np
import torch.nn.functional as F
from functools import lru_cache
@lru_cache(None)
def targets():
    root=Path(__file__).resolve().parents[3]
    return json.loads((root/'diagnostic_targets.json').read_text())['selected']
def selected(tag,layer):
    n,s=tag.split('_',1)[1].split('-')
    extras=targets().get(n+'-'+s,[])
    return layer in {0,1,2,3,42,*extras}
def snapshot(args):
    aa=list(args)
    aa[5]=aa[5].clone()
    if aa[9]:
        cm=list(aa[11]);cm[3]=cm[3].clone();cm[4]=cm[4].clone();aa[11]=tuple(cm)
    return tuple(aa)
@lru_cache(None)
def cpu_reference():
    import importlib.util
    p=Path(__file__).resolve().parents[3]/'E0/candidate/app/fast_cpu_experts.py'
    spec=importlib.util.spec_from_file_location('r11_frozen_e0_expert',p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod.fast_decode_forward
def compare(a,b):
    a=a.detach().float().cpu().numpy().astype('float64').ravel();b=b.detach().float().cpu().numpy().astype('float64').ravel()
    return dict(max_abs=float(abs(a-b).max()),mean_abs=float(abs(a-b).mean()),ref_rms=float(np.sqrt(np.mean(b*b))),finite=bool(np.isfinite(a).all() and np.isfinite(b).all()))

def private_module(module):
    # Share read-only parameters, but never the containers that own writable state.
    import copy
    obj=copy.copy(module)
    obj._modules=module._modules.copy()
    obj._buffers=module._buffers.copy()
    return obj

def reference_attention(block,hidden,args,tag,actual,res):
    import types,switch,fast_small_ops
    a=private_module(block.attn)
    a.kv_cache=args[5].clone()
    if a.compress_ratio:
        cp=private_module(a.compressor)
        cp.kv_state=args[11][3].clone()
        cp.score_state=args[11][4].clone()
        cp.kv_cache=a.kv_cache[:,a.window_size:]
        cp.freqs_cis=a.freqs_cis
        cp.forward=types.MethodType(switch.ref_methods[0],cp)
        a.compressor=cp
        assert getattr(getattr(a,'indexer',None),'use_learned',False) is False
    # Use the same implementation as E0's 'fixed' variant, including the CPU
    # Sinkhorn and normal TP attention collective, without switching any live class.
    pre=type(block).hc_pre
    env=dict(pre.__globals__,hc_split_sinkhorn=fast_small_ops.sinkhorn_cpu)
    hc=types.FunctionType(pre.__code__,env,pre.__name__,pre.__defaults__,pre.__closure__)
    x,po,co=hc(block,hidden,block.hc_attn_fn,block.hc_attn_scale,block.hc_attn_base)
    length,step=map(int,tag.split('_',1)[1].split('-'))
    y=switch.ref_methods[1](a,block.attn_norm(x),length+step-1)
    y=block.hc_post(y,hidden,po,co)
    res['actual_GE_vs_E0_fixed_post_attention_residual']=compare(actual,y)
    return a
def run(block,flat,ids,w,routed,y,hidden,args,tag,shared,post,comb,ffn_args):
    import r7_model as g,r6_model as m,fast_small_ops as ops
    from settings import RUN
    rank=int(os.getenv('LOCAL_RANK'));layer=block.layer_id
    obs=dict(layer=layer,rank=rank,step=tag,local_experts=int(((ids>=64*rank)&(ids<64*(rank+1))).sum().item()))
    bank=block.ffn.experts
    # Packed post-HBM rows start with an exact FP32 copy of the FP16 activation.
    flat0=flat[:,:bank.hidden_size].to(torch.float16)
    cpu=cpu_reference()(bank,flat0,ids,w)
    kind='HBM' if layer<3 else 'CPU_packed'
    obs[kind+'_actual_vs_E0_cpu_same_flat_ids_weights']=compare(routed,cpu)
    if layer<3 and obs['local_experts']:
        # Preserve the exact route to distinguish weight rounding from activation
        # rounding later using CPU alone; never substitute a synthetic token.
        path=RUN/f'expert_input_{tag}_L{layer}_r{rank}.npz'
        np.savez_compressed(path,flat=flat0.detach().cpu().numpy(),ids=ids.detach().cpu().numpy(),
                           weights=w.detach().float().cpu().numpy(),actual=routed.detach().float().cpu().numpy(),
                           reference=cpu.detach().float().cpu().numpy())
        obs['expert_fixture']=path.name
    # Replay on every rank with its *own* pre-forward cache and identical hidden;
    # the extra diagnostic collective is on copies and never changes the live path.
    eager_args=snapshot(args)
    partial,e_po,e_co=g.attention(hidden,*eager_args)
    summed=partial.clone()
    torch.distributed.all_reduce(summed,group=g.att_pg)
    e_flat,e_sh,e_y,e_post,e_comb,e_ids,e_w=g.ffn(summed,hidden,e_po,e_co,*ffn_args)
    with torch.device(hidden.device):
        fixed=reference_attention(block,hidden,args,tag,y,obs)
    obs['E0_fixed_vs_GE_eager_kv_write']=compare(eager_args[5],fixed.kv_cache)
    if fixed.compress_ratio:
        obs['E0_fixed_vs_GE_eager_compress_kv_write']=compare(eager_args[11][3],fixed.compressor.kv_state)
    del fixed
    for lab,a,b in [('flat',flat0,e_flat),('shared',shared,e_sh),('post_attention_residual',y,e_y),
                    ('ffn_post',post,e_post),('ffn_comb',comb,e_comb),('gate_weights',w,e_w)]:
        obs['actual_GE_vs_same_input_eager_'+lab]=compare(a,b)
    aa=ids.detach().cpu().flatten().tolist();bb=e_ids.detach().cpu().flatten().tolist()
    obs['gate_ids_equal']=aa==bb
    obs['gate_ids_overlap']=len(set(aa)&set(bb))
    aw=dict(zip(aa,w.detach().float().cpu().flatten().tolist()))
    bw=dict(zip(bb,e_w.detach().float().cpu().flatten().tolist()))
    obs['gate_weights_l1_by_expert']=sum(abs(aw.get(k,0.)-bw.get(k,0.)) for k in set(aw)|set(bw))
    if rank==0:
        mixes=m.hc_proj(hidden,block.hc_attn_fn)
        s,b=block.hc_attn_scale.detach(),block.hc_attn_base.detach()
        ref=ops.sinkhorn_cpu(mixes,s,b)
        val=g.compiled(g.sinkhorn)(mixes,s,b)
        for label,a,z in zip(('pre','post','comb'),val,ref):obs['sinkhorn_'+label]=compare(a,z)
        h=block.ffn.gate
        flat0=flat[:,:h.weight.shape[-1]].to(torch.float16)
        scores=F.linear(flat0.float(),h.weight.detach().float())
        def rewrite(v):return (v.clamp(min=0)+torch.log1p(torch.exp(-v.abs()))).sqrt()
        obs['softplus_sqrt']=compare(g.compiled(rewrite)(scores),F.softplus(scores).sqrt())
        # args is an independent copy captured BEFORE the forward graph updates any slot.
        ae,ag=eager_args,snapshot(args)
        obs.update(compress_ratio=int(ae[9]),compress_trigger=bool(ae[10]))
        z=g.compiled(g.attention)(hidden,*ag)
        obs['attention_partial_GE_vs_same_math_eager']=compare(z[0],partial)
        obs['kv_write']=compare(ag[5],ae[5])
        if ae[9]:
            obs['compress_kv_write']=compare(ag[11][3],ae[11][3])
            # Unused score slots contain -inf in both copies.
            av,bv=ag[11][4],ae[11][4];mask=av.isfinite()&bv.isfinite()
            obs['score_mask_equal']=bool(torch.equal(av.isfinite(),bv.isfinite()))
            if mask.any().item():obs['compress_score_write']=compare(av[mask],bv[mask])
    with (RUN/f'sameinput_rank{rank}.jsonl').open('a') as f:f.write(json.dumps(obs)+'\n')
