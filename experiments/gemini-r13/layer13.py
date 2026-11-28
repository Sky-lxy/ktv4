"""TP4 numerical gate for the paired graph on a captured real R12 block."""
import json, os
from pathlib import Path
import torch, torch_npu
import torch.distributed as dist
from torch.utils._pytree import tree_map, tree_leaves
import r7_model as g
import r6_model as m
from verify13 import pair_graph,undo

rank=int(os.environ['LOCAL_RANK'])
torch.npu.set_device(rank)
dist.init_process_group('hccl')
g.att_pg=dist.new_group()
g.sum32=True
root=Path.cwd()
case=torch.load(root.parent/'gemini-r12/fixture'/f'rank{rank}.pt',map_location='cpu',weights_only=True)
def device(x):return x.npu(rank) if isinstance(x,torch.Tensor) else x
def diff(a,b):
    a,b=a.float().cpu(),b.float().cpu()
    if not torch.equal(torch.isfinite(a),torch.isfinite(b)) or torch.isnan(a).any() or torch.isnan(b).any() or not torch.equal(a.isneginf(),b.isneginf()) or not torch.equal(a.isposinf(),b.isposinf()):return float('inf')
    mask=a.isfinite()
    return (a[mask]-b[mask]).abs().max().item() if mask.any() else 0.
def render(raw,pos):
    prev,_,att,ff,packed=raw
    att=list(att)
    ratio=att[9]
    idx,direct,slot,st,phase,dst=g.metadata(pos,128,ratio,att[5].shape[1])
    att[6:9]=[idx,direct,slot]
    att[10]=bool(ratio and (pos+1)%ratio==0)
    att[12]=(st,phase,dst)
    # RoPE comes from the real captured case for both lanes. This checks the
    # state transition and graph lowering independently of RoPE table selection.
    return tuple(att),ff
def capture(a):return [a[5].clone()]+([v.clone() for v in a[11][3:5]] if a[9] else [])
def result_diffs(a,b):return [diff(x,y) for x,y in zip(a,b,strict=True)]
with torch.inference_mode():
    out=[]
    ratio=case[2][9]
    positions=(533, (534//ratio+1)*ratio-2,(534//ratio+1)*ratio-1) if ratio else (533,)
    for pos in positions:
        # Use two different hidden rows, replicate the captured TP merge exactly.
        prev=tree_map(device,case[0])
        wide=prev[0].float()
        dist.all_reduce(wide,group=g.att_pg)
        x0=g.merge(wide.to(prev[0].dtype),*prev[1:])
        x1=x0.roll(1,-1).contiguous()
        def oracle():
            raw=tree_map(device,case)
            a0,f0=render(raw,pos);a1,f1=render(raw,pos+1)
            y0=g.all_one(x0,False,a0,f0,case[4])
            state0=capture(a0)
            y1=g.all_one(x1,False,a1,f1,case[4])
            return [torch.cat((y0[0],y1[0])),torch.cat((y0[5],y1[5])),torch.cat((y0[6],y1[6])),*y0[1:5],*y1[1:5]],state0,capture(a1)
        outputs,state0,state1=oracle()
        for mode in ('eager','ge'):
            raw=tree_map(device,case)
            a0,f0=render(raw,pos);a1,f1=render(raw,pos+1)
            y=(g.compiled(pair_graph) if mode=='ge' else pair_graph)((x0,x1),False,a0,f0,a1,f1,case[4])
            output_diffs=result_diffs([*y[:3],*y[3],*y[4]],outputs)
            state_diffs=result_diffs(capture(a1),state1)
            undo(a1,y[-1])
            rollback_diffs=result_diffs(capture(a1),state0)
            out.append(dict(pos=pos,ratio=ratio,mode=mode,rank=rank,output=output_diffs,cache=state_diffs,rollback=rollback_diffs))
            Path(f'layer_rank{rank}.json').write_text(json.dumps(out,indent=2))
dist.destroy_process_group()

