import torch
import torch.distributed as dist
from step_timing import wrap


def move(values, device, dtype):
    return values.to(device=device, dtype=dtype)


to_host = wrap("d2h_with_wait", move)
to_device = wrap("h2d_with_wait", move)
reduce = wrap("allreduce_host", dist.all_reduce)


def shared_first(self, x, input_ids):
    flat = x.reshape(-1, self.dim)
    shared = self.shared_experts(flat)
    weights, ids = self.gate(flat, input_ids.flatten())
    host_x = to_host(flat, "cpu", torch.float32)
    host_ids = to_host(ids, "cpu", torch.int64)
    host_weights = to_host(weights, "cpu", torch.float32)
    partial = self.experts(host_x, host_ids, host_weights)
    if self._gloo is None:
        routed = to_device(partial, x.device, x.dtype)
        reduce(routed)
    else:
        reduce(partial, group=self._gloo)
        routed = to_device(partial, x.device, x.dtype)
    return (routed+shared).reshape_as(x)
