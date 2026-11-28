"""Static target verification and native MTP block for the TP4 runtime."""
import torch
import torch.distributed as dist
import r7_model as g
from verify13 import arguments,forward_pair,undo
from bridge12 import forward as host_one
from fast_moe import compact_shared_weights
from mtp_engine13 import GreedyMTP

def token_tensor(seq):
    return torch.tensor([seq],dtype=torch.int64,device='cpu').to('npu')
def greedy(scores):
    host=scores.float().cpu()
    if not host.isfinite().all():raise FloatingPointError('non-finite model logits')
    host[:,1]=-float('inf')
    return host.argmax(-1).tolist()
def score(module,x):
    return module.head(x,module.hc_head_fn,module.hc_head_scale,module.hc_head_base,module.norm)
def undo_pair(journal):
    for att,saved in journal:undo(att,saved)

class Target:
    def __init__(self,model,prefill):
        self.model=model
        self.prefill=prefill
    def verify(self,pos,seq):
        from dynamic_kv_cache import ensure_capacity
        ensure_capacity(self.model,pos+len(seq))
        tokens=token_tensor(seq)
        x=self.model.embed(tokens).unsqueeze(2).repeat(1,1,self.model.hc_mult,1)
        hidden,journal=forward_pair(self.model.layers,x,pos,tokens,True)
        # ParallelHead extracts the final sequence entry. Treat verification
        # positions as two independent rows to obtain both vocab distributions.
        rows=hidden.transpose(0,1).contiguous()
        logits=score(self.model,rows)
        return hidden,greedy(logits),journal
    rollback=staticmethod(undo_pair)
def end_one(routed,v,y,po,co):
    wide=routed.float()
    dist.all_reduce(wide,group=g.att_pg)
    return g.merge(wide.to(routed.dtype),v,y,po,co)

class Draft:
    def __init__(self,block):
        self.block=block
        compact_shared_weights(block.ffn.shared_experts)
    def prefill(self,hidden,seq):
        self.block.attn.kv_cache.zero_()
        g.active=False
        try:
            with torch.device('npu'):
                return greedy(self.block(hidden,0,token_tensor(seq)))[0]
        finally:g.active=True
    def advance(self,pos,hidden,seq):
        b=self.block
        tokens=token_tensor(seq)
        e=b.e_proj(b.enorm(b.embed(tokens)))
        x=e.unsqueeze(2)+b.h_proj(b.hnorm(hidden))
        if len(seq)==2:
            h,_=forward_pair([b],x,pos,tokens,True)
        else:
            att,ff=arguments(b,pos,tokens)
            flat,v,y,po,co,_,_=g.compiled(g.all_one)(x,False,att,ff,True)
            routed=host_one(b.ffn.experts,flat)
            h=g.compiled(end_one)(routed,v,y,po,co)
        return greedy(score(b,h))[0]

