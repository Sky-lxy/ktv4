"""One live trajectory: save the complete committed state before the speculative
token, then compare again immediately after undo. Also record repeated-control
drift separately using an identical post-prefill starting state."""
from pathlib import Path
s=Path('eager13.py').read_text()
exec(s[:s.index('with torch.inference_mode():\n    t,d=')])
def restore_full(states):
    for b,vs in zip([*model.layers,draft],states,strict=True):
        a=b.attn
        tensors=[a.kv_cache]
        if a.compress_ratio:tensors.extend((a.compressor.kv_state,a.compressor.score_state))
        for dst,src in zip(tensors,vs,strict=True):dst.copy_(src)
def phase(event,**fields):
    with open(f'fork_rank{rank}.jsonl','a') as f:
        print(json.dumps(dict(event=event,**fields)),file=f,flush=True)
with torch.inference_mode():
    t,d=Target(),Draft()
    p=prompt(125)
    h,first=t.prefill(p)
    proposal=d.prefill(h,p[1:]+[first])
    start=snapshot(124)
    baseline=[first]
    for pos in range(125,144):
        h,n=single(baseline[-1:],pos)
        d.advance(pos,h,[n]);baseline.append(n)
    phase('control',tokens=baseline)
    restore_full(start)
    running=[first]
    for pos in range(125,144):
        h,n=single(running[-1:],pos)
        # Reuse the one committed transition for both branches. Retain hidden
        # separately even if a subsequent GE invocation recycles its output.
        h=h.clone()
        must_reject=pos in (126,130,134)
        if must_reject:
            committed=snapshot(pos)
            jt=[]
            for layer in model.layers:
                att,_=arguments(layer,pos+1,ids([proposal]))
                jt.append((att,backup(att)))
            single([proposal],pos+1)
            t.rollback(jt)
            err=errors(committed,snapshot(pos))
            phase('same_commit_undo',pos=pos,per_layer_including_draft=err,max_abs=max(err))
        proposal=d.advance(pos,h,[n])
        running.append(n)
    phase('complete',generated=running,reference=baseline,match=running==baseline)
dist.destroy_process_group()

