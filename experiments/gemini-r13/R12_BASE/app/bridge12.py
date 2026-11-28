import torch
from pathlib import Path
loaded=False
def load():
    global loaded
    if not loaded:
        torch.ops.load_library(str(Path(__file__).with_name('bridge.so')))
        loaded=True
def buffers(bank,device):
    load()
    if hasattr(bank,'_buf12'):return bank._buf12
    h=bank.hidden_size;d=bank.w2.shape[-1]
    def cpu(n,t,pin=False):return torch.empty((1,n),dtype=t,device='cpu',pin_memory=pin)
    bank._buf12=(cpu(h+12,torch.float32,True),cpu(h,torch.float32),cpu(d,torch.float32),
                 cpu(h,torch.float16,True),torch.empty((1,h),device=device,dtype=torch.float16),
                 torch.zeros((1,h),device=device,dtype=torch.float16))
    return bank._buf12
def forward(bank,hidden):
    b=buffers(bank,hidden.device)
    return torch.ops.r12.bridge(hidden,bank.w13,bank.s13,bank.w2,bank.s2,*b,bank.expert_start,float(bank.swiglu_limit))

