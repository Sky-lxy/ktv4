"""Eager speculative controller with two sequential R12 target steps as an oracle."""
from pathlib import Path
import json,os,time
exec(Path('measure13.py').read_text().split('def snap(label):')[0])
from runtime import reset_cache
import switch,fast_moe
from verify13 import arguments,backup,undo
from mtp_engine13 import GreedyMTP
from fast_small_ops import fused_rms_forward
import r6_model as m
ref=sys.modules['dav_c100_v4_reference']
draft=load_draft(ref,args_seen[0],CHECKPOINT)
fast_moe.compact_shared_weights(draft.ffn.shared_experts)
variant='fixedAD_cross_uds_one_direct_hbm_packed_sum32_super'
switch.activate(variant)
g=r7_model
g.active=g.cross=g.one=g.pack=g.low=g.hbm=g.sum32=True
g.main_direct=False
g.hbm_count=2
g.att_pg=dist.new_group()
g.moe_pg=dist.new_group()
extra.prelock(model,count=g.hbm_count)
for layer in model.layers:
    layer.ffn.experts._native9=False
    layer.ffn.experts._zero_offsets=not bool(layer.ffn.experts.o13.count_nonzero() or layer.ffn.experts.o2.count_nonzero())
captured=[]
def hook(_,args):captured[:]=[args[0]]
model.head.register_forward_pre_hook(hook)
def ids(seq):return torch.tensor([seq],device='cpu',dtype=torch.long).npu(rank)
def pick(logits):
    score=logits[0].float().cpu()
    assert score.isfinite().all()
    score[1]=-float('inf')
    return score.argmax().item()
def single(seq,pos):
    with torch.device('npu'):
        result=model(ids(seq),pos)
    return captured[0],pick(result)
class Target:
    def prefill(self,prompt):
        reset_cache(model)
        for layer in model.layers:layer.ffn.experts._packed_input=False
        return single(prompt,0)
    def verify(self,pos,seq):
        h0,t0=single(seq[:1],pos)
        token=ids(seq[1:])
        journal=[]
        for layer in model.layers:
            a,_=arguments(layer,pos+1,token)
            journal.append((a,backup(a)))
        h1,t1=single(seq[1:],pos+1)
        return torch.cat((h0,h1),1),[t0,t1],journal
    def rollback(self,journal):
        for att,value in journal:undo(att,value)
class Draft:
    def prefill(self,h,seq):
        draft.attn.kv_cache.zero_()
        return self.advance(0,h,seq)
    def advance(self,pos,h,seq):
        g.active=False
        try:
            with torch.device('npu'):
                if pos==0:return pick(draft(h,0,ids(seq)))
                for i,t in enumerate(seq):logits=draft(h[:,i:i+1],pos+i,ids([t]))
                return pick(logits)
        finally:g.active=True
def snapshot(pos):
    # Compare all live KV/Compressor tensors on every layer, including inactive slots.
    states=[]
    for b in model.layers:
        a=b.attn
        group=[a.kv_cache]
        if a.compress_ratio:
            group.extend([a.compressor.kv_state,a.compressor.score_state])
        assert getattr(getattr(a,'indexer',None),'use_learned',False)==False
        states.append([v.detach().cpu().clone() for v in group])
    states.append([draft.attn.kv_cache.detach().cpu().clone()])
    return states
def errors(a,b):
    out=[]
    for aa,bb in zip(a,b,strict=True):
        ma=0
        for x,y in zip(aa,bb,strict=True):
            if not torch.equal(x.isneginf(),y.isneginf()) or not torch.equal(x.isposinf(),y.isposinf()) or x.isnan().any() or y.isnan().any():return [float('inf')]
            z=(x.float()-y.float()).abs().nan_to_num(0)
            ma=max(ma,z.max().item())
        out.append(ma)
    return out
root=Path.cwd()
hist=root.parent/'gemini-r8/acceptance/results'
def prompt(n):return json.loads((hist/('boundE0.json' if n==125 else f'E0_{n}.json')).read_bytes())['prompt_ids']
def record(item):
    with open(f'eager_rank{rank}.jsonl','a') as f:print(json.dumps(item),file=f,flush=True)
with torch.inference_mode():
    t,d=Target(),Draft()
    engine=GreedyMTP(t,d)
    for length,count in [(125,20),(128,50),(512,100),(1024,50)]:
        p=prompt(length)
        assert len(p)==length
        ref_ids=[]
        checks={}
        h,first=t.prefill(p);ref_ids.append(first)
        d.prefill(h,[*p[1:],first])
        for i in range(1,count):
            pos=length+i-1
            h,tok=single(ref_ids[-1:],pos);ref_ids.append(tok)
            d.advance(pos,h,[tok])
            if length==125 and pos in (126,130,134):checks[pos]=snapshot(pos)
        tokens=[engine.begin(p)]
        record(dict(event='prefill',length=length,id=tokens[0]))
        accepted=0
        steps=0
        while len(tokens)<count:
            pos=engine.position
            # Avoid stepping over a required reject position on the preceding pair.
            force=length==125 and (pos in checks or pos+1 in checks)
            step=engine.step(count-len(tokens),force)
            tokens.extend(step.ids);accepted+=step.accepted;steps+=1
            err=None
            if pos in checks:err=errors(checks[pos],snapshot(pos))
            record(dict(event='step',length=length,pos=pos,forced=force,accepted=step.accepted,
                        ids=step.ids,state_error=err,match=tokens==ref_ids[:len(tokens)]))
            if pos in checks and (len(err)!=44 or max(err)>=1e-4) or tokens!=ref_ids[:len(tokens)]:
                record(dict(event='failure',pos=pos,tokens=tokens,reference=ref_ids,err=err))
                break
        else:
            record(dict(event='complete',length=length,reference=ref_ids,generated=tokens,accepts=accepted,steps=steps))
            continue
        break
dist.destroy_process_group()

