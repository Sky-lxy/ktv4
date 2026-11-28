import json
from pathlib import Path
def collect(job,server,run_case,selection,fixture):
    r=job.parent
    prompts={q['id']:q['prompt_ids'] for q in json.loads((r.parent/'gemini-r11/eval_prompts.json').read_bytes())}
    candidates={'accept3':[],'reject':[]}
    for file in sorted(job.glob('*.json')):
        data=json.loads(file.read_bytes())
        if 'steps' not in data or data['label'].startswith(('warm_','eager_','prof_')):continue
        steps=data['steps'][1:]
        for name,length in [('accept3',3),('reject',1)]:
            for i in range(len(steps)-length+1):
                sub=steps[i:i+length]
                if all(x['accepted']==(name=='accept3') for x in sub):
                    candidates[name].append((i,data['label'],data['prompt_len']))
                    break
    plan=[]
    for name,choices in candidates.items():
        length=3 if name=='accept3' else 1
        for attempt,(start,label,n) in enumerate(sorted(choices)[:4]):
            selection.clear()
            batch=f'{name}_{attempt}'
            selection.update({start+i:dict(first=i==0,last=i==length-1,ordinal=i,batch=batch) for i in range(length)})
            p=prompts[label] if label in prompts else fixture(n)
            run_case(server,'prof_'+batch,p,1+2*(start+length))
            data=json.loads((job/f'prof_{batch}.json').read_bytes())
            actual=[x['accepted'] for x in data['steps'][start+1:start+1+length]]
            passed=actual==[name=='accept3']*length
            plan.append(dict(batch=batch,source=label,start=start,actual=actual,passed=passed))
            if passed:break
    (job/'profile_plan.json').write_text(json.dumps(dict(attempts=plan,validated=[x['batch'] for x in plan if x['passed']]),indent=2))
    selection.clear()

