import torch
from pathlib import Path
_loaded=False
def forward(bank,hidden):
    global _loaded
    if not _loaded:
        torch.ops.load_library(str(Path(__file__).resolve().with_name('moe.so')))
        _loaded=True
    if not hasattr(bank,'_r10_out'):
        bank._r10_out=torch.empty(1,bank.hidden_size,device='cpu',dtype=torch.float32)
        bank._r10_act=torch.empty(1,bank.w2.shape[-1],device='cpu',dtype=torch.float32)
    packed=hidden.to('cpu',torch.float32)
    torch.ops.r10.decode(packed,bank.w13,bank.s13,bank.w2,bank.s2,bank._r10_out,bank._r10_act,bank.expert_start,float(bank.swiglu_limit))
    return bank._r10_out.to(hidden.device,torch.float16)

