import torch
import torch_npu


class RotaryTables:
    def __init__(self):
        self.tables = {}

    def register(self, frequencies, device):
        assert frequencies.ndim == 3 and frequencies.size(-1) == 2
        assert frequencies.is_contiguous() and frequencies.storage_offset() == 0
        key = frequencies.untyped_storage().data_ptr()
        if key in self.tables:
            return
        real, imag = frequencies.detach().float().unbind(-1)
        cos = torch.cat((real, real), -1).to(device)
        sin = torch.cat((imag, imag), -1).to(device)
        self.tables[key] = (frequencies, cos, sin, -sin)

    def __call__(self, x, frequencies, inverse=False):
        base, cos, sin, neg = self.tables[frequencies.untyped_storage().data_ptr()]
        stride = base.stride(0)
        offset, remainder = divmod(frequencies.storage_offset(), stride)
        assert not remainder and frequencies.stride()[1:] == base.stride()[1:]
        step = 1 if len(frequencies) == 1 else frequencies.stride(0)//stride
        assert step > 0 and (len(frequencies)==1 or step*stride==frequencies.stride(0))
        span = slice(offset, offset+len(frequencies)*step, step)
        # clone explicitly provides zero-offset storage even for contiguous narrow views.
        c = cos[span].clone(memory_format=torch.contiguous_format)[None,:,None,:]
        s = (neg if inverse else sin)[span].clone(memory_format=torch.contiguous_format)[None,:,None,:]
        paired = x.float().unflatten(-1,(-1,2)).transpose(-1,-2).contiguous().flatten(-2)
        if x.ndim == 3:
            paired = paired.unsqueeze(-2)
        out = torch_npu.npu_rotary_mul(paired,c,s,rotary_mode="half")
        if x.ndim == 3:
            out = out.squeeze(-2)
        x.copy_(out.unflatten(-1,(2,-1)).transpose(-1,-2).contiguous().flatten(-2).to(x.dtype))
        return x
