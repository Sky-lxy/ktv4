import json
import subprocess
import time
from pathlib import Path
p=Path(__file__).resolve().parent
with (p/"resources.jsonl").open("a",buffering=1) as log:
 for _ in range(400):
    active=[]
    for label in ("baseline","hccl","gloo","profile"):
        pointer=p/("latest-"+label)
        if not pointer.exists(): continue
        run=Path(pointer.read_text().strip())
        if (run/"devices-after.txt").exists(): continue
        ranks=[]
        for path in sorted((run/"candidate/run").glob("rank[0-3].json")):
            pid=json.loads(path.read_text())["pid"]
            pp=Path("/proc")/str(pid)
            if not pp.exists(): continue
            try:
                stat=(pp/"stat").read_text().split(") ")[1].split()
                maps=(pp/"numa_maps").read_text().splitlines()
                pages={}
                for line in maps:
                    for part in line.split():
                        if part.startswith("N") and "=" in part:
                            node,count=part.split("=")
                            pages[node]=pages.get(node,0)+int(count)
                ranks.append(dict(pid=pid,cpu_ticks=int(stat[11])+int(stat[12]),pages=pages))
            except (FileNotFoundError, ProcessLookupError): pass
        active.append(dict(label=label,ranks=ranks))
    if active:
        try:
            result=subprocess.check_output(["npu-smi","info"],text=True,timeout=10)
        except Exception as exc:
            result=str(exc)
        log.write(json.dumps(dict(time=time.time(),active=active,smi=result))+"\n")
    elif (p/"latest-profile").exists(): break
    time.sleep(15)
