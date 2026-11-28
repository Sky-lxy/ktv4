import os, json, sys, subprocess
from pathlib import Path
import torch, torch_npu
import torch.distributed as dist
import legacy_reference as legacy
from draft13 import load_draft
from settings import CHECKPOINT
from types import SimpleNamespace
import extra, r7_model

rank = int(os.environ['LOCAL_RANK'])
torch.npu.set_device(rank)
dist.init_process_group('hccl')
torch.set_num_threads(44)
r7_model.sum32 = True
assert (CHECKPOINT/'.verified').read_text().strip() == 'a037dcf99003c6a46cb12b30d83ffb5519e5fa3f'
args_seen = []
original = legacy.load_reference_module
def reference():
    ref = original()
    orig_init = ref.Transformer.__init__
    def init(model,args):
        args_seen.append(args)
        orig_init(model,args)
    ref.Transformer.__init__ = init
    return ref
legacy.load_reference_module = reference
model = legacy.make_model(2048)
legacy.load_checkpoint(model)
from runtime import initialize
initialize(model)
def snap(label):
    torch.npu.synchronize()
    dist.barrier()
    if rank == 0:
        Path(label+'.smi').write_bytes(subprocess.check_output(['npu-smi','info']))
    with open('memory_rank%d.jsonl'%rank,'a') as f:
        print(json.dumps(dict(label=label,rank=rank,allocated_mib=torch.npu.memory_allocated()/2**20,reserved_mib=torch.npu.memory_reserved()/2**20)),file=f)
    dist.barrier()
ref=sys.modules['dav_c100_v4_reference']
with torch.inference_mode():
    snap('main_only')
    draft=load_draft(ref,args_seen[0],CHECKPOINT)
    assert draft.embed.weight.data_ptr()!=model.embed.weight.data_ptr()
    assert draft.head.weight.data_ptr()!=model.head.weight.data_ptr()
    snap('with_draft')
    for count in (1,2,3):
        extra.prelock(model,count=count)
        snap('resident_%d'%count)
    print('LOAD_OK',rank,len(dict(draft.named_parameters())),draft.ffn.experts.expert_start,draft.ffn.experts.expert_end,flush=True)
dist.destroy_process_group()

