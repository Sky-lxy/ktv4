"""TP-local native MTP weights for the R12 serving model."""
import contextlib
import json
import re
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open

def load_draft(ref, args, checkpoint):
    checkpoint = Path(checkpoint)
    rank, world = dist.get_rank(), dist.get_world_size()
    assert args.compress_ratios[43] == 0 and world == 4
    with torch.device('npu'):
        block = ref.MTPBlock(43, args)
        block.embed = ref.ParallelEmbedding(args.vocab_size, args.dim)
        block.head = ref.ParallelHead(args.vocab_size, args.dim, args.norm_eps, args.hc_eps)
    block.requires_grad_(False).eval()
    index = json.loads(next(checkpoint.glob('*safetensors.index.json')).read_bytes())['weight_map']
    experts = block.ffn.experts
    with contextlib.ExitStack() as stack:
        readers = {}
        def reader(key):
            file = index[key]
            if file not in readers:
                readers[file] = stack.enter_context(safe_open(checkpoint / file, framework='pt', device='cpu'))
            return readers[file]
        for name, dest in block.named_parameters():
            key = 'mtp.0.' + ('emb.tok_emb.weight' if name == 'embed.weight' else name)
            source = reader(key).get_tensor(key)
            if source.dtype == torch.int8:
                prefix = key.removesuffix('weight')
                scale, offset = (reader(prefix+field).get_tensor(prefix+field) for field in ('weight_scale','weight_offset'))
                source = source.float() * scale + offset
            if name in ('embed.weight','head.weight','attn.attn_sink','attn.wq_b.weight','attn.wo_a.weight'):
                source = source.chunk(world, 0)[rank]
            elif name == 'attn.wo_b.weight':
                source = source.chunk(world, 1)[rank]
            if dest.shape != source.shape:
                raise ValueError((key, dest.shape, source.shape))
            dest.copy_(source.to(dest.dtype).contiguous().clone())
        for key in index:
            m = re.fullmatch(r'mtp\.0\.ffn\.experts\.(\d+)\.w([123])\.(weight|weight_scale|weight_offset)',key)
            if m and experts.expert_start <= int(m[1]) < experts.expert_end:
                experts.load_tensor(int(m[1]), int(m[2]), m[3], reader(key).get_tensor(key))
    experts.finish_loading()
    assert block.head.weight.dtype == torch.float32 and experts.w13.device.type == 'cpu'
    torch.npu.synchronize()
    return block

