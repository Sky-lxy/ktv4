"""Hard reject test on the actual paired-GE engine using a shared prefill snapshot."""
import json
import torch
from verify13 import arguments
from native13 import token_tensor
def states(model,draft):
    arrays=[]
    for layer in [*model.layers,draft]:
        a=layer.attn
        group=[a.kv_cache]
        if a.compress_ratio:group.extend((a.compressor.kv_state,a.compressor.score_state))
        if getattr(getattr(a,'indexer',None),'use_learned',False):raise ValueError('unsupported learned-indexer state at this context')
        arrays.append(group)
    return arrays
def snapshot(arrays):
    return [[v.detach().cpu().clone() for v in group] for group in arrays]
def restore(arrays,values):
    for group,source in zip(arrays,values,strict=True):
        for v,y in zip(group,source,strict=True):v.copy_(y)
def compare(a,b):
    y=[]
    for u,v in zip(a,b,strict=True):
        mx=0.
        for x,z in zip(u,v,strict=True):
            if x.isnan().any() or z.isnan().any() or not torch.equal(x.isneginf(),z.isneginf()) or not torch.equal(x.isposinf(),z.isposinf()):
                mx=float('inf');break
            mx=max(mx,(x.float()-z.float()).abs().nan_to_num(nan=0).max().item())
        y.append(mx)
    return y
def run(job,rank,model,draft,engine,plain,hook,p):
    arrays=states(model,draft)
    first=engine.begin(p)
    proposal=engine.proposed
    origin=snapshot(arrays)
    ref=[first]
    after={}
    for pos in range(125,144):
        tok=plain(ref[-1:],pos)
        engine.draft.advance(pos,hook[0],[tok])
        ref.append(tok)
        if pos in (126,130,134):after[pos]=snapshot(arrays)
    restore(arrays,origin)
    engine.position=125;engine.current=first;engine.proposed=proposal
    out=[first];checks=[]
    while len(out)<20:
        pos=engine.position
        force=pos in after or pos+1 in after
        step=engine.step(20-len(out),force)
        out.extend(step.ids)
        if pos in after:
            errors=compare(snapshot(arrays),after[pos])
            checks.append(dict(pos=pos,forced=force,max_abs=max(errors),layer_errors=errors))
    res=dict(tokens=out,control=ref,match=ref==out,checks=checks,
        passed=ref==out and len(checks)==3 and max(x['max_abs'] for x in checks)<1e-4)
    (job/f'ge_hard_rank{rank}.json').write_text(json.dumps(res,indent=2))
    failed=torch.tensor([int(not res['passed'])],device='npu',dtype=torch.int32)
    torch.distributed.all_reduce(failed,op=torch.distributed.ReduceOp.MAX)
    if failed.item():
        # For a fixed committed prefix the rejected token must not influence
        # the retained row or the KV of the main model and draft. Keep this
        # paired-GE counterfactual separate from the single-row accuracy gate.
        restore(arrays,origin)
        engine.position=125
        engine.current=first
        engine.proposed=proposal
        independence=[]
        while engine.position<=134:
            pos=engine.position
            if pos not in after:
                engine.step(1,True)
                continue
            before=snapshot(arrays)
            current=engine.current
            proposed=engine.proposed
            def trial(second):
                hidden,ids,journal=engine.target.verify(pos,[current,second])
                engine.target.rollback(journal)
                draft_id=engine.draft.advance(pos,hidden[:,:1],[ids[0]])
                return snapshot(arrays),ids[0],draft_id
            kept,main_id,draft_id=trial(proposed)
            cases=[]
            for label,second in [('repeat',proposed),('replace_second',3 if proposed!=3 else 4)]:
                restore(arrays,before)
                alternate,other_id,other_draft=trial(second)
                errs=compare(kept,alternate)
                cases.append(dict(case=label,second=second,max_abs=max(errs),
                    per_layer=errs,main_id_equal=main_id==other_id,draft_id_equal=draft_id==other_draft))
                del alternate
            independence.append(dict(pos=pos,proposal=proposed,trials=cases))
            restore(arrays,kept)
            engine.current=main_id
            engine.proposed=draft_id
            engine.position+=1
        (job/f'ge_reject_isolation_rank{rank}.json').write_text(json.dumps(independence,indent=2))
    return res['passed']

