"""Decode-only TorchAir segments. Collectives, CPU experts and cache state stay eager."""
from functools import lru_cache
from pathlib import Path
import json
import os
import sys
import time
import torch
import torch.nn.functional as F
import torch_npu
from fast_attention import direct_cache_attention
from legacy_indices import fixed_window_indices,fixed_compressed_indices
from settings import RUN
import candidate

def norm(x,w):
    return torch_npu.npu_rms_norm(x.float(),w,epsilon=1e-6)[0].to(x.dtype)

def rotate(x,c,s):
    part=x[...,-64:]
    v=part.float().unflatten(-1,(-1,2)).transpose(-1,-2).contiguous().flatten(-2)
    if part.ndim==3: v=v.unsqueeze(-2)
    v=torch_npu.npu_rotary_mul(v,c,s,rotary_mode='half')
    if part.ndim==3: v=v.squeeze(-2)
    part.copy_(v.unflatten(-1,(2,-1)).transpose(-1,-2).contiguous().flatten(-2).to(x.dtype))
    return x

def prekv(x,pre,nw,wa,wq,wb,wk,kn,c,s):
    hidden=norm((pre.unsqueeze(-1)*x.float()).sum(2).to(x.dtype),nw)
    qr=norm(F.linear(hidden,wa),wq)
    q=F.linear(qr,wb).unflatten(-1,(16,512))
    q=(q.float()*torch.rsqrt(q.float().square().mean(-1,keepdim=True)+1e-6)).to(q.dtype)
    return hidden,qr,rotate(q,c,s),rotate(norm(F.linear(hidden,wk),kn),c,s)

def postkv(q,selected,sink,valid,c,s,oa,ob):
    logits=torch.matmul(q.float(),selected.float().transpose(-1,-2))*(512**-.5)
    logits=logits.masked_fill(~valid.unsqueeze(-2),float('-inf'))
    all_logits=torch.cat((logits,sink[None,None,:,None]),-1)
    probs=all_logits.softmax(-1)[...,:-1]
    out=torch.matmul(probs.to(q.dtype),selected).contiguous()
    out=rotate(out,c,s).view(1,1,2,4096)
    o=torch.einsum('bsgd,grd->bsgr',out,oa.view(2,1024,4096)).flatten(2)
    return F.linear(o,ob).float()

def hc_proj(x,w):
    flat=x.flatten(2).float()
    return F.linear(flat,w)*torch.rsqrt(flat.square().mean(-1,keepdim=True)+1e-6)

def hc_post(value,residual,po,co):
    return (po.unsqueeze(-1)*value.unsqueeze(-2)+(co.unsqueeze(-1)*residual.unsqueeze(-2)).sum(2)).to(residual.dtype)

def post_proj(value,residual,po,co,w):
    y=hc_post(value.to(residual.dtype),residual,po,co)
    return y,hc_proj(y,w)

def gate_shared(x,pre,nw,gw,fused,down,limit):
    flat=norm((pre.unsqueeze(-1)*x.float()).sum(2).to(x.dtype),nw).reshape(1,-1)
    scores=F.linear(flat.float(),gw.float())
    gate,up=F.linear(flat,fused).float().chunk(2,-1)
    if limit>0:
        gate=gate.clamp(max=limit)
        up=up.clamp(-limit,limit)
    shared=F.linear((F.silu(gate)*up).to(flat.dtype),down)
    return flat,scores,shared

def route(scores,gate,input_ids):
    if gate.score_func=='sigmoid': scores=scores.sigmoid()
    elif gate.score_func=='softmax': scores=scores.softmax(-1)
    else: scores=F.softplus(scores).sqrt()
    ids=(gate.tid2eid[input_ids.flatten()] if gate.hash else (scores+gate.bias).topk(gate.topk,dim=-1)[1])
    weights=scores.gather(1,ids)
    if gate.score_func!='softmax': weights=weights/weights.sum(-1,keepdim=True)
    return weights*gate.route_scale,ids

def merge(routed,shared,y,po,co):
    return hc_post((routed+shared).reshape(1,1,-1),y,po,co)

@lru_cache(4096)
def tables(source,pos,device):
    t=source[pos:pos+1]
    c=t[...,0].repeat(1,2)[None,:,None,:].contiguous().to(device)
    s=t[...,1].repeat(1,2)[None,:,None,:].contiguous().to(device)
    return c,s,-s

active=False
graphs={}
counts={}
compile_times=[]
first_executions=[]
def install(ref):
    global original
    original=ref.Block.forward
    ref.Block.forward=forward
def setup():
    if graphs:return
    import torchair
    from torchair.configs.compiler_config import CompilerConfig
    config=CompilerConfig()
    if os.environ['R6_GE_CONFIG']=='static':
        config.experimental_config.frozen_parameter=True
        config.experimental_config.keep_inference_input_mutations=True
    backend=torchair.get_npu_backend(compiler_config=config)
    def track(gm,example_inputs):
        start=time.monotonic()
        fn=backend(gm,example_inputs)
        compile_times.append(time.monotonic()-start)
        measured=False
        def invoke(*args):
            nonlocal measured
            if measured:return fn(*args)
            started=time.monotonic()
            out=fn(*args)
            torch.npu.synchronize()
            first_executions.append(time.monotonic()-started)
            measured=True
            return out
        if getattr(fn,'_boxed_call',False):invoke._boxed_call=True
        return invoke
    from torch.utils._device import DeviceContext
    from torch.overrides import _get_current_function_mode,_pop_mode_temporarily
    @lru_cache(maxsize=4096)
    def view(weight):
        return weight.detach()
    def bind(fn):
        compiled=torch.compile(fn,backend=track,dynamic=False,fullgraph=True)
        def call(*values):
            args=tuple(view(v) if isinstance(v,torch.nn.Parameter) else v for v in values)
            if isinstance(_get_current_function_mode(),DeviceContext):
                with _pop_mode_temporarily():
                    return compiled(*args)
            return compiled(*args)
        return call
    for fn in (hc_proj,prekv,postkv,post_proj,gate_shared,merge):
        graphs[fn.__name__]=bind(fn)

def forward(block,x,start_pos,input_ids):
    import r6_profile
    if r6_profile.active:
        with torch.profiler.record_function('R6_layer_'+str(block.layer_id)):
            return dispatch(block,x,start_pos,input_ids)
    return dispatch(block,x,start_pos,input_ids)

def dispatch(block,x,start_pos,input_ids):
    if not active or start_pos==0 or x.shape[:2]!=(1,1):
        return original(block,x,start_pos,input_ids)
    a=block.attn
    ratio=a.compress_ratio
    if ratio and (start_pos+1)%ratio==0:
        counts['eager_compress']=counts.get('eager_compress',0)+1
        return original(block,x,start_pos,input_ids)
    counts['compiled_layers']=counts.get('compiled_layers',0)+1
    setup()
    g=graphs
    pre,po,co=candidate.sink(g['hc_proj'](x,block.hc_attn_fn),block.hc_attn_scale,block.hc_attn_base)
    c,s,inverse=tables(a.freqs_cis,start_pos,x.device)
    hidden,qr,q,k=g['prekv'](x,pre,block.attn_norm.weight,a.wq_a.weight,a.q_norm.weight,a.wq_b.weight,a.wkv.weight,a.kv_norm.weight,c,s)
    win=a.window_size
    indices=fixed_window_indices(win,1,1,start_pos)
    if ratio:
        extra=(a.indexer(hidden,qr,start_pos,win) if a.indexer is not None else fixed_compressed_indices(ratio,1,1,start_pos,win))
        indices=torch.cat((indices,extra),-1)
    a.kv_cache[0,start_pos%win].copy_(k[0,0])
    if ratio:a.compressor(hidden,start_pos)
    if a.kv_cache.shape[1]<=indices.shape[-1]:
        selected=a.kv_cache.unsqueeze(1)
        valid=indices[...,:a.kv_cache.shape[1]]>=0
    else:
        if indices.shape[-1]<192:indices=F.pad(indices,(0,192-indices.shape[-1]),value=-1)
        selected=a.kv_cache[0,indices.clamp(min=0).long()]
        valid=indices>=0
    partial=g['postkv'](q,selected,a.attn_sink,valid,c,inverse,a.wo_a.weight,a.wo_b.weight)
    torch.distributed.all_reduce(partial)
    y,mixes=g['post_proj'](partial,x,po,co,block.hc_ffn_fn)
    pre,po,co=candidate.sink(mixes,block.hc_ffn_scale,block.hc_ffn_base)
    gate=block.ffn.gate
    shared=block.ffn.shared_experts
    flat,scores,sh=g['gate_shared'](y,pre,block.ffn_norm.weight,gate.weight,shared._fused_w13,shared.w2.weight,shared.swiglu_limit)
    w,ids=route(scores,gate,input_ids)
    routed=block.ffn.experts(flat,ids,w)
    torch.distributed.all_reduce(routed)
    return g['merge'](routed,sh,y,po,co)

def record(command):
    if not active:return
    from torch._dynamo.utils import counters
    with (RUN/('graph_rank'+os.environ['LOCAL_RANK']+'.jsonl')).open('a') as f:
        f.write(json.dumps(dict(step=command['id'],position=command['position'],graphs=len(compile_times),compile_callback_s=sum(compile_times),first_execution_s=sum(first_executions),breaks=dict(counters['graph_break']),counts=counts))+'\n')

