import functools
import torch
import torch.nn.functional as F
import torchair
from torchair.configs.compiler_config import CompilerConfig

resident={}
mode=None
def prelock(model,int8=False,count=4):
    global mode
    if int8!=mode:
        resident.clear()
        torch.npu.empty_cache()
        mode=int8
    if resident and len(resident)<count:
        torch.npu.empty_cache()
    dropped=[key for key in resident if key >= count]
    if dropped:
        for key in dropped:del resident[key]
        torch.npu.empty_cache()
    for layer in model.layers[:9 if int8 else count]:
        bank=layer.ffn.experts
        if bank.layer_index not in resident:
            assert bank.o13.count_nonzero().item()==0 and bank.o2.count_nonzero().item()==0
            # Convert on CPU once. Expert IDs stay dynamic during the request.
            if int8:
                resident[bank.layer_index]=tuple(t.npu() for t in (bank.w13,bank.w2,bank.s13,bank.s2))
                continue
            resident[bank.layer_index]=tuple((q.float()*s[:,:,None]).half().npu() for q,s in ((bank.w13,bank.s13),(bank.w2,bank.s2)))

def expert_math(x,ids,mix,w13,w2,start,limit,s13=None,s2=None):
    local=ids[0]-start
    out=torch.zeros_like(x,dtype=torch.float32)
    for slot in range(ids.shape[1]):
        ix=local[slot:slot+1]
        idx=ix.clamp(0,63)
        a=w13.index_select(0,idx)[0]
        b=w2.index_select(0,idx)[0]
        if s13 is not None:
            a=a.half()*s13.index_select(0,idx)[0].half()[:,None]
            b=b.half()*s2.index_select(0,idx)[0].half()[:,None]
        gate,up=F.linear(x,a).chunk(2,-1)
        z=F.silu(gate.clamp(max=limit))*up.clamp(-limit,limit)
        value=F.linear(z,b).float()
        out=out+value*(mix[0,slot]*((ix>=0)&(ix<64)))
    return out.to(x.dtype)
@functools.lru_cache(None)
def resident_fn():
    cfg=CompilerConfig()
    return torch.compile(expert_math,backend=torchair.get_npu_backend(compiler_config=cfg),fullgraph=True,dynamic=False)
def expert(bank,x,ids,w):
    if mode:
        a,b,s,t=resident[bank.layer_index]
        return resident_fn()(x,ids,w,a,b,bank.expert_start,bank.swiglu_limit,s,t)
    a,b=resident[bank.layer_index]
    return resident_fn()(x,ids,w,a,b,bank.expert_start,bank.swiglu_limit)

# Only pure FFN and merge have no state mutations. Learn TorchAir input and
# return ordering once for every fixed signature, using actual runtime tensors.
@functools.lru_cache(None)
def direct(fn):
    variants={}
    cfg=CompilerConfig()
    cfg.experimental_config.frozen_parameter=True
    backend=torchair.get_npu_backend(compiler_config=cfg)
    rec={}
    def capture(gm,ex):
        inner=backend(gm,ex)
        def run(*args):
            vals=inner(*args)
            rec['args']=tuple(id(x) for x in args)
            rec['out']=tuple(id(x) for x in vals)
            rec['inner']=inner
            return vals
        return run
    fast=torch.compile(fn,backend=capture,fullgraph=True,dynamic=False)
    def wrapper(*args):
        sig=tuple((tuple(x.shape),x.stride(),x.dtype,x.device,x.storage_offset(),x.requires_grad) if isinstance(x,torch.Tensor) else x for x in args)
        if sig not in variants:
            rec.clear()
            out=fast(*args)
            result=out if isinstance(out,tuple) else (out,)
            pos={id(x):i for i,x in enumerate(args) if isinstance(x,torch.Tensor)}
            if not rec or not all(i in pos for i in rec['args']) or not all(id(x) in rec['out'] for x in result):
                variants[sig]=None
            else:variants[sig]=(rec['inner'],tuple(pos[t] for t in rec['args']),tuple(rec['out'].index(id(x)) for x in result),isinstance(out,tuple))
            return out
        selected=variants[sig]
        if selected is None:return fast(*args)
        inner,ins,outs,multi=selected
        raw=inner(*(args[i] for i in ins))
        return tuple(raw[i] for i in outs) if multi else raw[outs[0]]
    return wrapper
