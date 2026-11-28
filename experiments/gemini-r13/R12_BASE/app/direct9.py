import collections,functools
import torch,torchair
from torchair.configs.compiler_config import CompilerConfig
from torch.utils._pytree import tree_flatten,tree_unflatten

counts=collections.Counter()
@functools.lru_cache(None)
def wrapper(fn):
    cfg=CompilerConfig()
    cfg.experimental_config.frozen_parameter=True
    cfg.experimental_config.keep_inference_input_mutations=True
    backend=torchair.get_npu_backend(compiler_config=cfg)
    record={}; cache={}
    def capture(gm,examples):
        native=backend(gm,examples)
        def run(*args):
            raw=native(*args)
            record.update(native=native,inputs=list(map(id,args)),outputs=list(map(id,raw)))
            return raw
        return run
    slow=torch.compile(fn,backend=capture,fullgraph=True,dynamic=False)
    def call(layer,*args):
        vals,spec=tree_flatten(args)
        indices={id(x):i for i,x in enumerate(vals) if isinstance(x,torch.Tensor)}
        def key(i,x):
            if not isinstance(x,torch.Tensor):return x
            return (tuple(x.shape),x.stride(),x.dtype,x.device,x.storage_offset(),x.requires_grad,indices[id(x)])
        sig=(layer,repr(spec),tuple(key(i,x) for i,x in enumerate(vals)))
        if sig not in cache:
            record.clear()
            result=slow(*args)
            flat,outspec=tree_flatten(result)
            try:
                order=[indices[i] for i in record['inputs']]
                outs=[('raw',record['outputs'].index(id(v))) if id(v) in record['outputs'] else ('arg',indices[id(v)]) for v in flat]
                cache[sig]=record['native'],order,outs,outspec
            except (KeyError,ValueError):
                counts['fallback_signatures']+=1
                cache[sig]=None
            counts['first_calls']+=1
            return result
        if cache[sig] is None:
            counts['fallback_calls']+=1
            return slow(*args)
        native,order,outs,outspec=cache[sig]
        raw=native(*(vals[i] for i in order))
        counts['direct_layer_'+str(layer)]+=1
        return tree_unflatten([raw[i] if source=='raw' else vals[i] for source,i in outs],outspec)
    return call
