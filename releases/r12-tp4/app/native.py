import ctypes as C
from pathlib import Path
import torch
fn=C.CDLL(str(Path(__file__).resolve().with_name('libmoe.so'))).moe
fn.argtypes=[C.c_int]*3+[C.c_float]+[C.c_void_p]*11
fn.restype=None
def native(bank,x,ids,weights):
    # Same sorted expert/slot order used by the reference.
    ix=sorted(range(len(ids)),key=lambda i:ids[i])
    ix=[i for i in ix if bank.expert_start<=ids[i]<bank.expert_end]
    local=torch.tensor([ids[i]-bank.expert_start for i in ix],device='cpu',dtype=torch.int32)
    mix=torch.tensor([weights[i] for i in ix],device='cpu',dtype=torch.float32)
    h,m=bank.hidden_size,bank.intermediate_size
    assert x.is_contiguous() and x.dtype==torch.float32 and h%16==m%16==0
    act=torch.empty(len(ix),m,device='cpu');out=torch.empty(1,h,device='cpu')
    offsets=(None,None) if bank._zero_offsets else (bank.o13,bank.o2)
    args=(x,local,mix,bank.w13,bank.w2,bank.s13,bank.s2,*offsets,act,out)
    fn(len(ix),h,m,bank.swiglu_limit or 0,*[t.data_ptr() if t is not None else None for t in args])
    return out
