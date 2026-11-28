"""Optional rank-0 Kineto capture; installed only for diagnostic RPCs."""
from contextlib import nullcontext
import os
from pathlib import Path
import torch
capture=None
root_span=None
active=False
def span(name):
    return torch.profiler.record_function('R13_'+name) if active else nullcontext()
def begin(cmd,job):
    global active,capture,root_span
    config=cmd.get('profile')
    if not config or int(os.environ['LOCAL_RANK'])!=0:return
    if config['first']:
        import torch_npu.profiler as p
        path=Path(job)/'profile'/config['batch']
        capture=p.profile(activities=[p.ProfilerActivity.CPU,p.ProfilerActivity.NPU],record_shapes=True,
            experimental_config=p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1,aic_metrics=p.AiCMetrics.PipeUtilization),
            on_trace_ready=p.tensorboard_trace_handler(str(path)))
        capture.start()
    active=True
    root_span=span('verify_step_'+str(config['ordinal']))
    root_span.__enter__()
def end(cmd):
    global active,capture,root_span
    if not active:return
    root_span.__exit__(None,None,None)
    active=False
    if cmd['profile']['last']:
        torch.npu.synchronize()
        capture.stop()
        capture=None

