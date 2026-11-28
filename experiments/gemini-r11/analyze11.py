import os,json,sys,math,hashlib
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
R=Path(__file__).resolve().parent;P=R.parent
def get(p):return json.loads(p.read_text())
def save(p,x):
    tmp=p.with_name(f'.{p.name}.{os.getpid()}.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(p)
def logits(d,tag,i):return np.load(d/'candidate/run'/f'{tag}-{i}.npy')
def result(d,tag):return get(d/'results'/(tag+'.json'))['generated_ids']
def shape_stats(a,b):
    a=a.astype(np.float64).ravel();b=b.astype(np.float64).ravel();diff=np.abs(a-b)
    return dict(max_abs=float(diff.max()),mean_abs=float(diff.mean()),cos=float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30)))
def metrics(a,b,chosen):
    assert a.shape==b.shape and a.ndim==1 and np.isfinite(a).all() and np.isfinite(b).all()
    out=shape_stats(a,b)
    def lp(x):
        x=x.astype(np.float64);x-=x.max();return x-np.log(np.exp(x).sum())
    p,q=lp(a),lp(b);k1=np.argsort(-a,kind='stable')[:5];k2=np.argsort(-b,kind='stable')[:5]
    out.update(kl=float(np.exp(p)@(p-q)),e_nll=float(-p[chosen]),c_nll=float(-q[chosen]),top1=int(k1[0]==k2[0]),top5_exact=int(set(k1)==set(k2)),top5_overlap=len(set(k1)&set(k2))/5)
    out.update(e_top=int(k1[0]),c_top=int(k2[0]),chosen=int(chosen),
               e_gap12=float(a[k1[0]]-a[k1[1]]),c_gap12=float(b[k2[0]]-b[k2[1]]),
               e_gap_to_c=float(a[k1[0]]-a[k2[0]]),c_gap_to_e=float(b[k2[0]]-b[k1[0]]))
    return out
def summary(rows):
    avg=lambda k:float(np.mean([x[k] for x in rows]))
    return dict(n=len(rows),kl_mean=avg('kl'),kl_p95=float(np.percentile([x['kl'] for x in rows],95)),delta_ppl_pct=100*math.expm1(avg('c_nll')-avg('e_nll')),ppl_e=math.exp(avg('e_nll')),ppl_c=math.exp(avg('c_nll')),top1=avg('top1'),top5_set=avg('top5_exact'),top5_overlap=avg('top5_overlap'),mean_abs=avg('mean_abs'),cosine=avg('cos'),max_abs=max(x['max_abs'] for x in rows))
def collect(d,t,ref,tag,oracle):
    # Bind reuse to the identity of the two complete input series, not just labels.
    def sig(series,label):
        files=[(series/'candidate/run'/f'{label}-{i}.npy').stat() for i in range(len(oracle))]
        return [str(series),label,[(s.st_ino,s.st_size,s.st_mtime_ns) for s in files]]
    key=hashlib.sha256(json.dumps(['r11-metrics-v2',oracle,sig(ref,tag),sig(d,t)],separators=(',',':')).encode()).hexdigest()
    folder=R/'metrics_cache';folder.mkdir(exist_ok=True);target=folder/(key+'.json')
    if target.exists():return get(target)
    rows=[metrics(logits(ref,tag,i),logits(d,t,i),x) for i,x in enumerate(oracle)]
    save(target,rows)
    return rows
def archive():
    ref=P/'gemini-r8/acceptance';cand=P/'gemini-r10/R10_FINAL';out={}
    for n in (128,1024):
        tag=f'E0_{n}';oracle=result(ref,tag)
        for lab,d,free,forced in [('warmE0',ref,f'warmE0_{n}',f'forcedwarmE0_{n}'),('R10',cand,f'hot_{n}',f'forced_{n}')]:
            seq=result(d,free);t=free if seq[:-1]==oracle[:-1] else forced
            rows=collect(d,t,ref,tag,oracle)
            out[f'{lab}_{n}']=dict(source=t,first_diff_index0=next((i for i,(x,y) in enumerate(zip(seq,oracle)) if x!=y),None),summary=summary(rows),steps=rows)
    save(R/'archive_metrics.json',out)
def main():
    archive()
    if '--archive' in sys.argv:return
    ref=R/'E0';layers=[];abl={};qsets={};flips=[]
    for n in (128,1024):
        oracle=result(P/'gemini-r8/acceptance',f'E0_{n}')[:10]; tag=f'capture_E0_{n}'
        for lab in ('warmE0','R10','noHBM','noCPP','noCOL'):
            d=ref if lab=='warmE0' else R/lab;t=('capture' if lab in ('warmE0','R10') else 'ablate')+f'_{lab}_{n}'
            if not (d/'results'/f'{t}.json').exists():continue
            rows=collect(d,t,ref,tag,oracle);abl[t]=dict(steps=rows,summary=summary(rows))
            if lab in ('warmE0','R10'):
                for step in ([0,1] if n==128 else [0,1,5,6]):
                    for i in range(43):
                        suffix=f'-{step}-L{i}.npy'
                        layers.append(dict(n=n,step0=step,layer=i,candidate=lab,**shape_stats(np.load(ref/'layers'/(tag+suffix)),np.load(d/'layers'/(t+suffix)))))
    save(R/'layers_summary.json',layers);save(R/'ablations.json',abl)
    tok=Tokenizer.from_file(os.environ['KTV4_MODEL_PATH']+'/tokenizer.json')
    for lab,d in [('warmE0',ref),('R10',R/'R10')]:
        rows=[];texts=[]
        for q in get(R/'eval_prompts.json'):
            tag='E0_'+q['id'];t=lab+'_'+q['id']
            if not (d/'results'/f'{t}.json').exists():continue
            oracle=result(ref,tag);seq=result(d,t)
            good=t if seq[:-1]==oracle[:-1] else 'teacher_'+t
            if not (d/'results'/f'{good}.json').exists():continue
            pairs=collect(d,good,ref,tag,oracle);rows+=pairs
            for i,m in enumerate(pairs):
                if not m['top1']:
                    flips.append(dict(id=q['id'],variant=lab,index0=i,e_word=tok.decode([m['e_top']],False),c_word=tok.decode([m['c_top']],False),**m))
            def natural(dd,free,sequence):
                stop=next((i for i in range(64) if int(logits(dd,free,i).argmax())==1),None)
                return dict(first_raw_eos_index0=stop,text=tok.decode(sequence[:stop],False),censored_at_64=stop is None)
            texts.append(dict(id=q['id'],oracle=tok.decode(oracle,False),candidate=tok.decode(seq,False),expected=q['expected'],teacher=good,
                              natural_e0=natural(ref,tag,oracle),natural_candidate=natural(d,t,seq)))
        qsets[lab]=dict(summary=summary(rows) if rows else None,texts=texts)
    save(R/'quality.json',qsets)
    save(R/'matched_top1_flips.json',flips)
if __name__=='__main__':
    main()
    if '--archive' not in sys.argv and (R/'final_cards.txt').is_file() and os.environ.get('R6_GE_CONFIG')=='static':
        import review11,gate11,branchA11
        review11.view()
        gate11.run()
        branchA11.run()
