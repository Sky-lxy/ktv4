"""Compare serial eager/GE and paired GE with identical input storage.
Inspect the journal against prestep slots untouched by lane zero."""
from pathlib import Path
import json,os
source=Path('layer13.py').read_text()
exec(source.split('with torch.inference_mode():')[0])
from verify13 import backup
with torch.inference_mode():
    raw=tree_map(device,case)
    prev=raw[0]
    wide=prev[0].float()
    dist.all_reduce(wide,group=g.att_pg)
    x0=g.merge(wide.to(prev[0].dtype),*prev[1:])
    x1=x0.roll(1,-1).contiguous()
    pos=638
    a0,f0=render(raw,pos);a1,f1=render(raw,pos+1)
    initial=capture(a0)
    def reset():
        for dst,src in zip([a0[5],*a0[11][3:5]],initial):dst.copy_(src)
    def serial(op):
        reset()
        y0=op(x0,False,a0,f0,case[4])
        s0=capture(a0)
        y1=op(x1,False,a1,f1,case[4])
        return [torch.cat((y0[0],y1[0])),torch.cat((y0[5],y1[5])),torch.cat((y0[6],y1[6])),*y0[1:5],*y1[1:5]],s0,capture(a1)
    ref,s0,s1=serial(g.all_one)
    rpt,b0,b1=serial(g.all_one)
    compiled,c0,c1=serial(g.compiled(g.all_one))
    reset()
    expected=backup(a1)
    y=g.compiled(pair_graph)((x0,x1),False,a0,f0,a1,f1,case[4])
    pair=[*y[:3],*y[3],*y[4]]
    journal_error=result_diffs(y[-1],expected)
    undo(a1,y[-1])
    row=dict(rank=rank,pos=pos,ratio=a0[9],eager_repeat=result_diffs(ref,rpt),
        single_ge_vs_eager=result_diffs(compiled,ref),pair_ge_vs_eager=result_diffs(pair,ref),
        pair_ge_vs_single_ge=result_diffs(pair,compiled),saved_slot_vs_initial=journal_error,
        restored_vs_single_ge=result_diffs(capture(a1),c0),restored_vs_single_eager=result_diffs(capture(a1),s0))
    Path(f'isolate_rank{rank}.json').write_text(json.dumps(row,indent=2))
dist.destroy_process_group()

