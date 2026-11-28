"""Four persistent TP ranks on the R12 UDS protocol, with batched token replies."""
import os, time, json
from pathlib import Path
r=Path(__file__).resolve().parent
job=Path(os.environ['R13_JOB'])
rank=int(os.environ['LOCAL_RANK'])
work=job/'cann'/str(rank)
work.mkdir(parents=True,exist_ok=True)
os.environ['ASCEND_WORK_PATH']=str(work)
# Load the identical R12 model as the memory probe.
exec((r/'measure13.py').read_text().split('def snap(label):')[0])
from runtime import forward_step
from native13 import Target,Draft
from mtp_engine13 import GreedyMTP
import transport
import prof13
variant='fixedAD_cross_uds_one_direct_hbm_packed_sum32_super'
is_mtp=os.environ['R13_VARIANT']=='mtp'
hook=[]
stats={}
def save_hidden(_,args):hook[:]=[args[0]]
def plain(tokens,position,backend_variant=variant):
    cmd=dict(tokens=tokens,position=position,id=f'r13-{position}',variant=backend_variant,
             sampling=dict(temperature=0,mask_eos=True),_uds=True)
    rep=forward_step(model,cmd)
    token=torch.tensor([rep['token_id'] if rank==0 else 0],dtype=torch.int64,device='npu')
    dist.broadcast(token,src=0)
    return token.item()
def prefill(prompt):
    tok=plain(prompt,0)
    return hook[0],tok
if is_mtp:
    draft=load_draft(sys.modules['dav_c100_v4_reference'],args_seen[0],CHECKPOINT)
    model.head.register_forward_pre_hook(save_hidden)
    class TimedDraft(Draft):
        def prefill(self,*args):
            start=time.perf_counter()
            value=super().prefill(*args)
            stats['draft_prefill_ms']=1000*(time.perf_counter()-start)
            return value
        def advance(self,*args):
            start=time.perf_counter()
            with prof13.span('mtp_layer'):
                value=super().advance(*args)
            stats['draft_ms']=1000*(time.perf_counter()-start)
            return value
    class TimedTarget(Target):
        def verify(self,*args):
            start=time.perf_counter()
            with prof13.span('target_43_layers'):
                val=super().verify(*args)
            stats['target_ms']=1000*(time.perf_counter()-start)
            return val
    engine=GreedyMTP(TimedTarget(model,prefill),TimedDraft(draft))
    from oracle13 import SerialTarget,SerialDraft
    def eager_one(tokens,position):
        tok=plain(tokens,position,'fixedAD_eager_sum32')
        import r6_model, r7_model
        assert r7_model.sum32 and not r6_model.active and not r7_model.active
        return tok
    def eager_prefill(tokens):
        tok=eager_one(tokens,0)
        return hook[0],tok
    oracle=GreedyMTP(SerialTarget(model,eager_prefill,eager_one,hook),SerialDraft(draft))
sock=transport.open_listener(job,rank)
(job/f'ready{rank}').touch()
with torch.inference_mode():
    while True:
        conn,_=sock.accept()
        with conn:
            cmd=transport.receive(conn)
            if cmd['action']=='stop':
                if rank==0:transport.send(conn,dict(id=cmd['id']))
                break
            if cmd['action']=='hard_test':
                import gate13
                passed=gate13.run(job,rank,model,draft,engine,plain,hook,cmd['tokens'])
                import layer_gate13
                layer_gate13.run(job,rank,model,engine,plain,hook,cmd['tokens'])
                if rank==0:transport.send(conn,dict(id=cmd['id'],passed=passed))
                continue
            stats.clear()
            start=time.perf_counter()
            try:
                prof13.begin(cmd,job)
                active_engine=(oracle if cmd.get('oracle') else engine) if is_mtp else None
                if cmd['action']=='begin':
                    prompt=cmd['tokens']
                    cur=active_engine.begin(prompt) if is_mtp else plain(prompt,0)
                    pos=len(prompt)
                    batch=[cur];accepted=None
                elif is_mtp:
                    step=active_engine.step(cmd['remaining'],cmd.get('force',False))
                    batch,accepted=step.ids,step.accepted
                else:
                    cur=plain([cur],pos);pos+=1;batch=[cur];accepted=None
                if rank==0:
                    with prof13.span('uds_send'):
                        transport.send(conn,dict(id=cmd['id'],tokens=batch,accepted=accepted,
                            step_ms=(time.perf_counter()-start)*1000,**stats))
                prof13.end(cmd)
            except Exception as exc:
                if rank==0:transport.send(conn,dict(id=cmd['id'],error=repr(exc)))
                raise
dist.destroy_process_group()

