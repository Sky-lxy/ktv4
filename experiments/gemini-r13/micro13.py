import json, time, os, re
from pathlib import Path
import torch, torch_npu
from safetensors import safe_open
from cpu_experts import CPUExpertMoE
import bridge12
from settings import CHECKPOINT
torch.npu.set_device(0)
torch.set_num_threads(44)
torch.manual_seed(233)
bank=CPUExpertMoE(256,4096,2048,0,4,json.loads((CHECKPOINT/'config.json').read_bytes())['swiglu_limit'],4)
index=json.loads(next(CHECKPOINT.glob('*safetensors.index.json')).read_bytes())['weight_map']
for shard in sorted({p for k,p in index.items() if k.startswith('layers.4.ffn.experts.')}):
    with safe_open(CHECKPOINT/shard,framework='pt',device='cpu') as f:
        for key in f.keys():
            m=re.fullmatch(r'layers\.4\.ffn\.experts\.(\d+)\.w([123])\.(weight|weight_scale|weight_offset)',key)
            if m and int(m[1])<64:bank.load_tensor(int(m[1]),int(m[2]),m[3],f.get_tensor(key))
bank.finish_loading()
assert not (bank.o13.count_nonzero() or bank.o2.count_nonzero())
torch.ops.load_library(str(Path('pair13.so').resolve()))
def alloc(n,t,pin=False):return torch.empty((2,n),dtype=t,pin_memory=pin)
buffers=(alloc(4108,torch.float32,True),alloc(4096,torch.float32),alloc(2048,torch.float32),alloc(4096,torch.float16,True),torch.empty((2,4096),device='npu',dtype=torch.float16),torch.zeros((2,4096),device='npu',dtype=torch.float16))
h=torch.randn(2,4096).half().float()
results=[]
for overlap in (0,1,2):
    ids=torch.tensor([[2,7,65,66,67,68],[[9,15],[2,15],[2,7]][overlap]+[69,70,71,72]]).float()
    arg=torch.cat([h,ids,torch.arange(1.,7.).expand(2,-1)/21],1).npu()
    def sequential():return [bridge12.forward(bank,row).clone() for row in arg.split(1)]
    def paired():return torch.ops.r13.pair(arg,bank.w13,bank.s13,bank.w2,bank.s2,*buffers,0,float(bank.swiglu_limit))
    reference=torch.cat(sequential());err=(reference.float()-paired().float()).abs().max().item()
    # Timed serial path has two calls, no diagnostic clones.
    a,b=arg.split(1)
    def serial():bridge12.forward(bank,a);bridge12.forward(bank,b)
    def bench(fn):
        for _ in range(8):fn()
        torch.npu.synchronize()
        t=time.perf_counter()
        for _ in range(200):fn()
        torch.npu.synchronize()
        return 5*(time.perf_counter()-t)
    results.append(dict(overlap=overlap,n=200,max_abs=err,serial_ms=bench(serial),pair_ms=bench(paired)))
    Path('micro13.json').write_text(json.dumps(results,indent=2))

