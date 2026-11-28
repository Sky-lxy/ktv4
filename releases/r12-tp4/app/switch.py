import sys
import candidate
import fast_small_ops
import fast_attention
import d_ref
def prepare(ref, patch):
    classes=(ref.Compressor,ref.Attention)
    originals=[c.forward for c in classes]
    d_ref.patch_attention_cache(ref)
    global d_methods, ref_methods
    d_methods=[c.forward for c in classes]
    for c,orig in zip(classes,originals):
        c.forward=orig
        delattr(c,'_fixed_cache_write')
    patch(ref)
    ref_methods=[c.forward for c in classes]
def activate(variant):
    ref=sys.modules['dav_c100_v4_reference']
    import rope_fixed
    ref.apply_rotary_emb=rope_fixed.rope_fused_half if variant.startswith('fixed') else fast_small_ops.rope_fused_half
    ref.Compressor.forward,ref.Attention.forward=d_methods if 'D' in variant else ref_methods
    ref.hc_split_sinkhorn=candidate.sink if 'A' in variant else fast_small_ops.sinkhorn_cpu
    ref.sparse_attn=fast_attention.direct_cache_attention_fp16 if 'E2' in variant else fast_attention.direct_cache_attention
