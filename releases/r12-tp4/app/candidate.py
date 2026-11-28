import ctypes,os,sys,json,time
from pathlib import Path
import torch,torch_npu as n
import torch.nn.functional as F
import fast_small_ops as ops
root=Path(os.environ['R4_ROOT'])
params={}
def sink(x,scale,base,h=4,it=20,eps=1e-6):
    if x.numel()!=24 or h!=4:return ops.sinkhorn_cpu(x,scale,base,h,it,eps)
    if not hasattr(sink,'fun'):
        sink.lib=ctypes.CDLL(str(root/'sink.so'));sink.fun=sink.lib.sink4
        sink.fun.argtypes=[ctypes.c_void_p]*4+[ctypes.c_float,ctypes.c_int];sink.fun.restype=None
        sink.out=torch.empty(24,device='cpu',dtype=torch.float32)
    key=(scale.data_ptr(),base.data_ptr())
    if key not in params:params[key]=(scale.detach().float().cpu().contiguous(),base.detach().float().cpu().contiguous())
    s,b=params[key];v=x.detach().float().cpu().contiguous()
    sink.fun(v.data_ptr(),s.data_ptr(),b.data_ptr(),sink.out.data_ptr(),eps,it)
    out=sink.out.to(x.device,copy=True).reshape(x.shape)
    return out[...,:4],out[...,4:8],out[...,8:].reshape(*x.shape[:-1],4,4)
def post_mm(x,residual,post,comb):
    a=torch.cat((comb.reshape(4,4).T,post.reshape(4,1)),dim=1)
    b=torch.cat((residual.reshape(4,-1).float(),x.reshape(1,-1).float()),dim=0)
    return (a@b).view_as(residual).to(x.dtype)
def post_mode(mode,x,residual,post,comb):
    if mode=='mm':return post_mm(x,residual,post,comb)
    a=comb.reshape(4,4).T
    b=residual.reshape(4,-1).float()
    if mode=='addmm':value=torch.addmm(post.reshape(4,1)*x.reshape(1,-1),a,b)
    else:
        ah=a.half().float();bh=b.half().float()
        value=(ah@bh)+((a-ah)@bh)+(ah@(b-bh))+post.reshape(4,1)*x.reshape(1,-1)
    return value.reshape_as(residual).to(x.dtype)
ones={}
def rms(x,eps):
    k=(x.device,x.shape[-1])
    if k not in ones:ones[k]=torch.ones(x.shape[-1],dtype=torch.float32,device=x.device)
    return n.npu_rms_norm(x.float(),ones[k],epsilon=eps)[0]
def pre(mod,x,fn,s,b):
    if x.shape[:2]!=(1,1):return mod._orig_pre(x,fn,s,b)
    ref=sys.modules['dav_c100_v4_reference'];flat=x.flatten(2).float()
    mixes=F.linear(rms(flat,mod.norm_eps),fn)
    pre,post,comb=ref.hc_split_sinkhorn(mixes,s,b,mod.hc_mult,mod.hc_sinkhorn_iters,mod.hc_eps)
    y=torch.mm(pre.reshape(1,4),flat.reshape(4,-1)).view(1,1,-1)
    return y.to(x.dtype),post,comb
def post(mod,x,res,po,co):
    if x.shape[:2]!=(1,1):return mod._orig_post(x,res,po,co)
    return post_mode(mod._r4_post_mode,x,res,po,co)
def routed(mod,x,ids):
    if x.shape[:2]!=(1,1):return mod._orig_moe(x,ids)
    flat=x.reshape(1,-1)
    host=flat.to('cpu',torch.float32)
    trace=getattr(mod,'_sample_overlap',False)
    if trace:
        anchor,begin,finish=[torch.npu.Event(enable_timing=True) for _ in range(3)]
        anchor.record()
        anchor_lo=time.perf_counter();anchor.synchronize();anchor_hi=time.perf_counter()
        begin.record()
    shared=mod.shared_experts(flat)
    if trace:
        finish.record()
        cpu_start=time.perf_counter()
    with torch.device('cpu'):
        g=mod.gate
        scores=F.linear(host,g._host_w)
        if g.score_func=='softmax':scores=scores.softmax(-1)
        elif g.score_func=='sigmoid':scores=scores.sigmoid()
        else:scores=F.softplus(scores).sqrt()
        idx=g._host_ids[mod._host_token].reshape(1,-1) if g.hash else (scores+g._host_bias).topk(g.topk,-1).indices
        weight=scores.gather(1,idx)
        if g.score_func!='softmax':weight/=weight.sum(-1,keepdim=True)
        partial=mod.experts(host,idx,weight*g.route_scale)
    if trace:
        cpu_end=time.perf_counter()
        finish.synchronize()
        start_ms=anchor.elapsed_time(begin);end_ms=anchor.elapsed_time(finish)
        lower=max(0., min(cpu_end,anchor_lo+end_ms/1000)-max(cpu_start,anchor_hi+start_ms/1000))
        with open('overlap_rank'+os.environ['LOCAL_RANK']+'.jsonl','a') as f:
            f.write(json.dumps(dict(layer=mod._r4_layer,host_cpu_ms=(cpu_end-cpu_start)*1000,device_shared_ms=end_ms-start_ms,overlap_lower_ms=lower*1000))+'\n')
    partial=partial.to(flat.device,flat.dtype)
    torch.distributed.all_reduce(partial)
    return (partial+shared).reshape_as(x)
def install(model,flags):
    ref=sys.modules['dav_c100_v4_reference']
    if 'A' in flags:ref.hc_split_sinkhorn=sink
    if 'C' in flags:
        ref.Block._r4_post_mode=json.loads((root/'unit_C.json').read_text())['mode']
        ref.Block._orig_pre=ref.Block.hc_pre;ref.Block._orig_post=ref.Block.hc_post
        ref.Block.hc_pre=pre;ref.Block.hc_post=post;ref.r4_rms=rms
    if 'B' in flags:
        torch.npu.config.allow_internal_format=True
        fmts=[]
        use_half_hc=os.environ.get('R4_HALF_HC')=='1'
        if use_half_hc:
            previous=ref.Block.hc_pre
            def half_hc(mod,x,fn,scale,base):
                if x.shape[:2]!=(1,1):return previous(mod,x,fn,scale,base)
                flat=x.flatten(2).float()
                norm=torch.rsqrt(flat.square().mean(-1,keepdim=True)+mod.norm_eps)
                mixes=F.linear(flat.half(),mod._r4_hc[fn.data_ptr()]).float()*norm
                pre,post,comb=ref.hc_split_sinkhorn(mixes,scale,base,mod.hc_mult,mod.hc_sinkhorn_iters,mod.hc_eps)
                return (pre.unsqueeze(-1)*flat.view_as(x)).sum(2).to(x.dtype),post,comb
            ref.Block.hc_pre=half_hc
        for layer in model.layers:
            if use_half_hc:
                layer._r4_hc={w.data_ptr():n.npu_format_cast(w.half(),29) for w in (layer.hc_attn_fn,layer.hc_ffn_fn)}
                fmts.extend(n.get_npu_format(w) for w in layer._r4_hc.values())
            a=layer.attn;g=a.n_local_groups
            a.r4_wot=a.wo_a.weight.view(g,a.o_lora_rank,-1).transpose(1,2).contiguous()
            shared=layer.ffn.shared_experts
            for mat in (a.wq_a,a.wq_b,a.wkv,a.wo_b,shared.w2,shared):
                name='_fused_w13' if mat is shared else 'weight'
                w=getattr(mat,name)
                assert w.dtype==torch.float16 and w.ndim==2
                nz=n.npu_format_cast(w,29)
                if name=='weight':w.data=nz
                else:setattr(mat,name,nz)
                fmts.append(n.get_npu_format(getattr(mat,name)))
        Path('formats'+os.environ['LOCAL_RANK']+'.json').write_text(json.dumps(fmts))
        assert all(i==29 for i in fmts)
    if 'E' in flags:
        klass=type(model.layers[0].ffn);klass._orig_moe=klass.forward;klass.forward=routed
        for i,layer in enumerate(model.layers):
            layer.ffn._r4_layer=i
            g=layer.ffn.gate;g._host_w=g.weight.detach().cpu().float()
            if g.hash:g._host_ids=g.tid2eid.detach().cpu().long()
            else:g._host_bias=g.bias.detach().cpu().float()

