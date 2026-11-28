"""Slow independent verification used to measure the draft's eager acceptance."""
from native13 import token_tensor,greedy,undo_pair
from verify13 import arguments,backup
import r7_model as g
import torch

class SerialTarget:
    def __init__(self,model,prefill,single,hook):
        self.model,self.prefill,self.single,self.hook=model,prefill,single,hook
    def verify(self,pos,seq):
        from dynamic_kv_cache import ensure_capacity
        ensure_capacity(self.model,pos+len(seq))
        first=self.single(seq[:1],pos)
        h0=self.hook[0].clone()
        journal=[]
        for block in self.model.layers:
            att,_=arguments(block,pos+1,token_tensor(seq[1:]))
            journal.append((att,backup(att)))
        second=self.single(seq[1:],pos+1)
        return torch.cat((h0,self.hook[0]),1),[first,second],journal
    rollback=staticmethod(undo_pair)

class SerialDraft:
    def __init__(self,block):self.block=block
    def prefill(self,h,seq):
        self.block.attn.kv_cache.zero_()
        return self.advance(0,h,seq)
    def advance(self,pos,h,seq):
        old=g.active
        g.active=False
        try:
            with torch.device('npu'):
                if not pos:return greedy(self.block(h,0,token_tensor(seq)))[0]
                for i,token in enumerate(seq):
                    output=self.block(h[:,i:i+1],pos+i,token_tensor([token]))
                return greedy(output)[0]
        finally:g.active=old

