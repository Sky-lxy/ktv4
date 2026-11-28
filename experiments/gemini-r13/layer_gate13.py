"""Compare the final layer hidden on a real pair with identical input and KV state."""
import json
import torch
import r7_model as graph
from bridge12 import forward as cpu_one
from native13 import end_one, token_tensor
from verify13 import arguments, forward_pair


def run(job, rank, model, engine, plain, hook, prompt):
    layer_id = 5
    layer = model.layers[layer_id]
    rows = []
    for position in (125, 126, 127):
        token = engine.begin(prompt)
        draft = engine.proposed
        for step in range(len(prompt), position):
            token = plain([token], step)
            draft = engine.draft.advance(step, hook[0], [token])
        inputs = token_tensor([token, draft])
        x = model.embed(inputs).unsqueeze(2).repeat(1, 1, model.hc_mult, 1)
        x, _ = forward_pair(model.layers[:layer_id], x, position, inputs, True)
        att = layer.attn
        buffers = [att.kv_cache, att.compressor.kv_state, att.compressor.score_state]
        origin = [v.clone() for v in buffers]

        def reset():
            for live, saved in zip(buffers, origin, strict=True):
                live.copy_(saved)
            torch.npu.synchronize()

        def serial():
            reset()
            parts = []
            for i in range(2):
                att_args, ff_args = arguments(layer, position+i, inputs[:, i:i+1])
                flat, v, y, po, co, _, _ = graph.all_one(
                    x[:, i:i+1], False, att_args, ff_args, True)
                routed = cpu_one(layer.ffn.experts, flat)
                h = end_one(routed, v, y, po, co)
                parts.append(h.detach().float().cpu().clone())
            return torch.cat(parts, dim=1)

        reference = serial()
        repeat = serial()
        reset()
        paired, _ = forward_pair([layer], x, position, inputs, True)
        paired = paired.detach().float().cpu()
        error = (paired-reference).abs()
        finite = bool(torch.isfinite(error).all())
        reset()
        again, _ = forward_pair([layer], x, position, inputs, True)
        repeat_ge = (paired-again.detach().float().cpu()).abs().max().item()
        reset()
        changed = x.clone()
        changed[:,1].neg_()
        alternative, _ = forward_pair([layer], changed, position, inputs, True)
        causal_error = (paired[:,0]-alternative[:,0].detach().float().cpu()).abs().max().item()
        rows.append(dict(layer=layer_id, pos=position, ratio=att.compress_ratio,
            inputs=[token,draft], hidden_shape=list(paired.shape),
            eager_repeat_max_abs=(reference-repeat).abs().max().item(),
            ge_repeat_max_abs=repeat_ge, first_row_when_second_changed_max_abs=causal_error,
            ge_vs_eager_per_token=[error[:,i].max().item() for i in range(2)],
            passed=finite and error.max().item() < 0.001 and causal_error < 0.001))
        (job/f'layer_hidden_rank{rank}.json').write_text(json.dumps(rows, indent=2))
    # This diagnostic is called after the timed HTTP matrix and question set.
    # Keep rollback and vocabulary sampling identifiable in the final trace.
    if rank == 0:
        import native13
        import prof13
        from functools import wraps
        def annotated(fn, name):
            @wraps(fn)
            def capture(*args, **kwargs):
                if not prof13.active:
                    return fn(*args, **kwargs)
                with prof13.span(name):
                    return fn(*args, **kwargs)
            return capture
        engine.target.rollback = annotated(engine.target.rollback, 'rollback')
        native13.greedy = annotated(native13.greedy, 'sampling')
