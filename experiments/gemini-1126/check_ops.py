import os
import sys
from types import SimpleNamespace
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'app'))
import torch
import torch_npu
from resident_rotary import RotaryTables
from fast_small_ops import rope_fused_half
import fast_cpu_experts
from importlib.util import module_from_spec,spec_from_file_location
spec=spec_from_file_location("base_cpu",Path(__file__).parent/"base/fast_cpu_experts.py")
base=module_from_spec(spec)
spec.loader.exec_module(base)
torch.manual_seed(7)
torch.set_num_threads(1)
def linear(x,w,s,o):
    return (x@w.T)*s+o
obj=SimpleNamespace(_ready=True,_zero_offsets=False,expert_start=1,expert_end=4,hidden_size=8,swiglu_limit=2.,
    w13=torch.randn(3,12,8),s13=torch.rand(3,12),o13=torch.rand(3,12),
    w2=torch.randn(3,8,6),s2=torch.rand(3,8),o2=torch.rand(3,8),_linear=linear)
for ids in [[1,2,3],[2,0,2,3],[4,0]]:
    args=(torch.randn(1,8),torch.tensor([ids]),torch.rand(1,len(ids)))
    a=base.fast_decode_forward(obj,*args)
    b=fast_cpu_experts.fast_decode_forward(obj,*args)
    torch.testing.assert_close(a,b)
print("expert cases PASS",flush=True)
table=torch.randn(64,32,2)
rot=RotaryTables()
rot.register(table,"npu")
for t in (table[:15],table[15:16],table[:32:4],table[31].unsqueeze(0)):
 for inv in (False,True):
  for heads in (None,4):
   shape=(1,len(t),64) if heads is None else (1,len(t),heads,64)
   x=torch.randn(shape,dtype=torch.float16).to("npu")
   a=rope_fused_half(x.clone(),t,inv)
   b=rot(x.clone(),t,inv)
   assert torch.equal(a.cpu(),b.cpu()),(shape,t.stride(),inv)
print("16 RoPE comparisons exact; persistent tables:",len(rot.tables),flush=True)
