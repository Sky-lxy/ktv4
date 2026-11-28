from pathlib import Path
import csv,collections,json,os,sys
r=Path(__file__).resolve().parent
get=lambda path:json.loads(path.read_bytes())
def write(name,x):(r/name).write_text(json.dumps(x,ensure_ascii=False,indent=2))
def metric(d):
    verify=d['steps'][1:]
    accept=[x for x in verify if x['accepted'] is not None]
    return dict(tokens=len(d['tokens']),ttft_s=d['ttft_s'],effective_tpot=d['tpot_s'],tok_s=1/d['tpot_s'],
        accepts=sum(x['accepted'] for x in accept),verify_steps=len(accept),accept_rate=sum(x['accepted'] for x in accept)/len(accept) if accept else None,
        tokens_per_verify=sum(len(x['tokens']) for x in accept)/len(accept) if accept else None,
        mean_verify_ms=sum(x['step_ms'] for x in verify)/len(verify),
        mean_target_ms=sum(x['target_ms'] for x in verify)/len(verify) if verify and all('target_ms' in x for x in verify) else None,
        draft_prefill_ms=d['steps'][0].get('draft_prefill_ms'))
def analyze():
    matrix={}
    for folder in sorted(r.iterdir()):
        if not folder.is_dir() or not (folder/'hbm.jsonl').is_file():continue
        sample=[v for _,v in map(json.loads,(folder/'hbm.jsonl').read_text().splitlines()) if len(v)==4]
        matrix[folder.name]=dict(peak_mib=[max(v[i] for v in sample) for i in range(4)] if sample else None,cases={})
        for p in sorted(folder.glob('*.json')):
            d=get(p)
            if 'steps' not in d:continue
            m=metric(d)
            ref=r/'baseline_formal'/p.name
            if ref.exists():
                old=get(ref)
                m.update(relative_speedup=old['tpot_s']/d['tpot_s'],exact_ids=old['tokens']==d['tokens'],
                    token_match=sum(a==b for a,b in zip(old['tokens'],d['tokens']))/len(d['tokens']))
            matrix[folder.name]['cases'][p.stem]=m
    write('matrix13.json',matrix)
    if not (r/'mtp_formal').exists():return
    from tokenizers import Tokenizer
    sys.path.insert(0,str(r.parent/'gemini-r11'))
    from math_answers11 import answer
    from long_answers11 import extract
    tok=Tokenizer.from_file(str(Path(os.environ['KTV4_MODEL_PATH'])/'tokenizer.json'))
    categories=collections.defaultdict(list);diverged=[]
    for q in get(r.parent/'gemini-r11/eval_prompts.json'):
        key=q['id'];old=r/'baseline_formal'/f'{key}.json';new=r/'mtp_formal'/f'{key}.json'
        if not new.exists() or not old.exists():continue
        a,b=get(old),get(new);m=metric(b)
        ta,tb=(tok.decode(d['tokens'],skip_special_tokens=False) for d in (a,b))
        match=[x==y for x,y in zip(a['tokens'],b['tokens'],strict=True)]
        correct=ref_correct=None
        if key in ('q11','q12','q13','q14','q15'):
            expected=dict(q11='888',q12='8',q13='14',q14='[1,2,3]',q15='square')[key]
            ref_correct,correct=[answer(key,text)==expected for text in (ta,tb)]
        if q['group']=='long':
            expected=[int(v) for v in q['expected'].split(',')]
            ref_correct,correct=[extract(text)==expected for text in (ta,tb)]
        categories[q['group']].append(dict(id=key,match=sum(match),exact=all(match),correct=correct,baseline_correct=ref_correct,**m))
        if not all(match):diverged.append(dict(id=key,first_different_token=match.index(False),prompt=q['prompt'],reference=ta,candidate=tb))
    summary={}
    for k,rows in categories.items():
        steps=sum(z['verify_steps'] for z in rows)
        summary[k]=dict(questions=len(rows),accept_rate=sum(z['accepts'] for z in rows)/steps if steps else None,
            tokens_per_step=sum(z['tokens']-1 for z in rows)/steps if steps else None,
            effective_tok_s=sum(z['tokens']-1 for z in rows)/sum(z['effective_tpot']*(z['tokens']-1) for z in rows),
            mean_request_acceptance=sum(z['accept_rate'] or 0 for z in rows)/len(rows),
            exact=sum(z['exact'] for z in rows),positional_agreement=sum(z['match'] for z in rows)/sum(z['tokens'] for z in rows),
            correct=sum(z['correct'] for z in rows if z['correct'] is not None) if any(z['correct'] is not None for z in rows) else None,
            baseline_correct=sum(z['baseline_correct'] for z in rows if z['baseline_correct'] is not None) if any(z['baseline_correct'] is not None for z in rows) else None)
    write('quality13.json',dict(categories=summary,rows=categories,divergences=diverged))
def profiler():
    folder=r/'mtp_formal'
    out=[]
    plan=folder/'profile_plan.json'
    approved=set(get(plan).get('validated',[])) if plan.exists() else set()
    for trace in folder.glob('profile/*/**/trace_view.json'):
        if trace.relative_to(folder).parts[1] not in approved:continue
        raw=get(trace);events=raw if isinstance(raw,list) else raw['traceEvents']
        kernels=next(trace.parent.rglob('kernel_details.csv'),None) or next(trace.parent.parent.rglob('kernel_details.csv'),None)
        if not kernels:continue
        with kernels.open(encoding='utf-8-sig',newline='') as f:
            tasks=list(csv.DictReader(f))
        for step in [e for e in events if e.get('ph')=='X' and e.get('name','').startswith('R13_verify_step_')]:
            a=float(step['ts']);b=a+float(step['dur'])
            parts={}
            for e in events:
                if e.get('ph')!='X' or e.get('name') not in ('R13_target_43_layers','R13_mtp_layer','R13_uds_send','R13_rollback','R13_sampling'):continue
                start=float(e['ts']);end=start+float(e['dur'])
                if not a<=start<=end<=b:continue
                sample=[v for v in tasks if start<=float(v['Start Time(us)'])<end]
                dev=collections.Counter()
                for row in sample:
                    typ=row['Type'];group='HCCL' if any(s in typ.lower() for s in ('hcom','hccl','allreduce','all_reduce')) else 'device_copy' if 'memcpy' in typ.lower() else 'other_device'
                    dev[group]+=float(row['Duration(us)'])/1000
                cpu=collections.Counter()
                for sub in events:
                    if sub.get('ph')!='X':continue
                    t=float(sub['ts'])
                    if not start<=t<end:continue
                    name=sub['name']
                    group=('host_expert_inclusive' if name in ('r13::pair','r12::bridge') else 'host_sync_inclusive' if 'synchronize' in name.lower() else 'host_aten_copy_inclusive' if name=='aten::copy_' else None)
                    if group:cpu[group]+=float(sub.get('dur',0))/1000
                tag=e['name']
                if tag=='R13_sampling':
                    # Both target verification and draft selection sample logits.
                    # These intervals are children of the respective parent spans.
                    tag='sampling_'+str(1+sum(k.startswith('sampling_') for k in parts))
                parts[tag]=dict(host_wall_ms=(end-start)/1000,device_task_sums_ms=dict(dev),host_inclusive_ms=dict(cpu),kernel_count=len(sample))
            accounted=sum(v['host_wall_ms'] for k,v in parts.items() if not k.startswith('sampling_'))
            out.append(dict(phase=trace.relative_to(folder).parts[1],name=step['name'],total_ms=(b-a)/1000,
                other_host_ms=(b-a)/1000-accounted,spans=parts))
    if out:write('profiler13.json',out)
if __name__=='__main__':analyze();profiler()

