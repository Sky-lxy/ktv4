import json
import statistics as stats
from pathlib import Path
from collections import defaultdict

root=Path(__file__).resolve().parent
rows={}
def load(p): return json.loads(p.read_text())
for variant in ("baseline","hccl","gloo","profile"):
    pointer=root/("latest-"+variant)
    if not pointer.exists():continue
    run=root/Path(pointer.read_text().strip()).name
    result=run/"request-result.json"
    if not result.exists():continue
    data=load(result)
    runpath=run/"candidate/run"
    output=data["generated_ids"]
    session=data["ranks"][0]["session"]
    worker=[load(runpath/f"result_{session}-{i}.json")["seconds"] for i in range(50)]
    first=rows.get("baseline",{}).get("ids",output)
    divergent=next((i+1 for i,(a,b) in enumerate(zip(first,output)) if a!=b),None)
    rows[variant]=dict(ttft_s=data["ttft_s"], tpot_s=data["tpot_s"],tail40_s=data["tail40_s"],
        ready_s=data["ready_s"],warmup_s=data["warmup_s"],rank0_tail40_s=stats.mean(worker[-40:]),
        rpc_residual_tail40_ms=(data["tail40_s"]-stats.mean(worker[-40:]))*1000,
        first_token_difference=divergent,ids=output)
    if not (runpath/"timing-0.jsonl").exists(): continue
    records=defaultdict(list)
    for path in sorted(runpath.glob("timing-*.jsonl")):
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if "warmup" in row["command"] or int(row["command"].split("-")[-1])<10:continue
            records[row["command"]].append(row)
    for backend in ("hccl","gloo"):
        chosen={key:value for key,value in records.items() if ("-gloo-" in key)==(backend=="gloo")}
        if not chosen:continue
        detail=rows[variant].setdefault("profile_by_reduce",{}).setdefault(backend,{})
        assert len(chosen)==40 and all(len(r)==4 for r in chosen.values())
        slow=[max(rs,key=lambda r:r["worker_s"]) for rs in chosen.values()]
        parts={k:stats.mean(r["host_s"][k] for r in slow)*1000 for k in slow[0]["host_s"]}
        parts["remaining_host_ms"]=stats.mean(r["worker_s"] for r in slow)*1000-sum(parts.values())
        detail["critical_rank_host_mean_ms"]=parts
        detail["cpu_rank_max_mean_ms"]=[1000*stats.mean(f(r["host_s"]["cpu_expert"] for r in rs)
            for rs in chosen.values()) for f in (max,stats.mean)]
(root/"summary.json").write_text(json.dumps(rows,indent=2))
for name, row in rows.items():
    print(name,{k:v for k,v in row.items() if k!="ids"})
