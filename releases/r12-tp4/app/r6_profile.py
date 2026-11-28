import os
import torch
from settings import RUN

prof=span=None
active=False
step=0
def before(cmd):
    global prof,span,active,step
    if os.environ['LOCAL_RANK']!='0' or not cmd['id'].startswith('profile-'):return
    step=cmd['position']
    if step==533:
        import torch_npu.profiler as p
        conf=p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1,aic_metrics=p.AiCMetrics.PipeUtilization)
        prof=p.profile(activities=[p.ProfilerActivity.CPU,p.ProfilerActivity.NPU],record_shapes=True,with_stack=False,experimental_config=conf,on_trace_ready=p.tensorboard_trace_handler(str(RUN/'prof_base')))
        prof.start()
    if prof:
        active=True
        span=torch.profiler.record_function('KTV4_decode_'+str(step))
        span.__enter__()
def after():
    global active,prof,span
    if active:
        span.__exit__(None,None,None)
        active=False
        if step==535:
            torch.npu.synchronize()
            prof.stop()
            prof=None

