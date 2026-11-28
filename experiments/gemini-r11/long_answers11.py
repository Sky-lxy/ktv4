"""Independent answer key from each prompt's field log; evaluate natural output only."""
import re
from analyze11 import R,get,save
def extract(s):
    head=s.replace('*','').replace('`','').strip()
    m=re.search(r'(?i)\bstation\s*(?:no\.?\s*|#\s*)?(\d+)\b([^.!?\n]{0,180})',head)
    if not m:
        m=re.match(r'\s*(\d+)\s*[,;:/–—-]\s*(\d+)\b',head)
        return [int(m[1]),int(m[2])] if m else None
    v=re.search(r'\b(\d+)\b',m[2])
    return [int(m[1]),int(v[1])] if v else None
def run():
    dataset={}
    for q in get(R/'eval_prompts.json'):
        if q['group']!='long':continue
        vals=[(int(v),int(k)) for k,v in re.findall(r'Station (\d+) recorded (\d+)',q['prompt'])]
        assert vals and len(set(k for _,k in vals))==len(vals)
        v,k=max(vals); assert sum(s==v for s,_ in vals)==1
        assert [k,v]==[int(t) for t in q['expected'].split(',')]
        dataset[q['id']]=dict(expected=[k,v],records=len(vals))
    scores={}
    for lab,group in get(R/'quality.json').items():
        rows=[]
        for item in group['texts']:
            q=item['id']
            if q not in dataset:continue
            expected=dataset[q]['expected']
            row=dict(id=q,**dataset[q])
            for label,key in [('e0','natural_e0'),('candidate','natural_candidate')]:
                pair=extract(item[key]['text'])
                row[label]=dict(answer=pair,correct=pair==expected if pair is not None else None)
            rows.append(row)
        scores[lab]=rows
    save(R/'long_answer_pairs.json',dict(dataset=dataset,measured=scores))
if __name__=='__main__':run()
