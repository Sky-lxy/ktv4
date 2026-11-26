import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

root=Path(__file__).resolve().parent
stats=defaultdict(lambda:dict(hbm=[],cpu=[],local=[]))
previous={}
for line in (root/"resources.jsonl").read_text().splitlines():
    row=json.loads(line)
    for entry in row["active"]:
        label=entry["label"]
        ranks=entry["ranks"]
        if len(ranks)!=4: continue
        fields=[int(n) for n in re.findall(r"\s(\d+)/\s*32768\s*\|",row["smi"])]
        if fields:stats[label]["hbm"].append(fields[:4])
        for rank,r in enumerate(ranks):
            p=r["pages"]
            if p: stats[label]["local"].append(p.get("N"+str((6,4,2,0)[rank]),0)/sum(p.values()))
            if r["pid"] in previous:
                ts,ticks=previous[r["pid"]]
                stats[label]["cpu"].append((r["cpu_ticks"]-ticks)/((row["time"]-ts)*100))
            previous[r["pid"]]=(row["time"],r["cpu_ticks"])
summary={}
for label,s in stats.items():
    summary[label]=dict(peak_sampled_hbm_mib_per_card=list(map(max,zip(*s["hbm"]))) if s["hbm"] else [],
        worker_cpu_cores_median=statistics.median(s["cpu"]) if s["cpu"] else None,
        rank_local_page_fraction_median=statistics.median(s["local"]) if s["local"] else None)
(root/"hardware_summary.json").write_text(json.dumps(summary,indent=2))
print(summary)
