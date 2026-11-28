from pathlib import Path
import json,hashlib,re,tarfile,subprocess
r=Path(__file__).resolve().parent
def get(name):return json.loads((r/name).read_bytes())
def rows(name):return [json.loads(x) for x in (r/name).read_text().splitlines()]
def mem(name):return [int(x) for x in re.findall(r'(\d+)\s*/\s*32768', (r/(name+'.smi')).read_text())[:4]]
result={'static_mib':{k:mem(k) for k in ['main_only','with_draft','resident_1','resident_2','resident_3']},
    'allocator':[rows(f'memory_rank{i}.jsonl') for i in range(4)],'micro':get('micro13.json'),
    'graph':[get(f'layer_rank{i}.json') for i in range(4)],'isolation':[get(f'isolate_rank{i}.json') for i in range(4)],
    'eager':{p.name:rows(p.name) for p in r.glob('eager_rank*.jsonl')},
    'fork':{p.name:rows(p.name) for p in r.glob('fork_rank*.jsonl')},
    'http':get('matrix13.json') if (r/'matrix13.json').exists() else None,
    'quality':get('quality13.json') if (r/'quality13.json').exists() else None,
    'profiler':get('profiler13.json') if (r/'profiler13.json').exists() else None}
(r/'summary13.json').write_text(json.dumps(result,indent=2))
paths=[p for p in r.iterdir() if p.is_file() and p.suffix in {'.py','.cpp','.sh','.log','.smi','.txt','.json','.jsonl'} and p.name not in ('fusion_result.json','build_cmd.py')]
for hbm in r.glob('*/hbm.jsonl'):
    paths.extend(p for p in hbm.parent.iterdir() if p.is_file() and p.suffix in {'.json','.jsonl','.log','.txt'})
    if (hbm.parent/'profile_plan.json').is_file():
        for pattern in ('trace_view.json','kernel_details.csv'):
            paths.extend(hbm.parent.glob('profile/**/'+pattern))
with tarfile.open(r/'evidence13.tgz','w:gz') as t:
    for p in sorted(paths):t.add(p,arcname=str(p.relative_to(r)))
    t.add(r/'R12_BASE/manifest.sha256',arcname='R12_BASE/manifest.sha256')
with (r/'evidence13.tgz').open('rb') as packed:
    digest=hashlib.file_digest(packed,'sha256').hexdigest()
(r/'evidence13.sha256').write_text(digest+'  evidence13.tgz\n')

