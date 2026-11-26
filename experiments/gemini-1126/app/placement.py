import json
import os
import sys
from pathlib import Path


def bind_local_worker():
    rank = int(os.environ["LOCAL_RANK"])
    buses = os.environ["KTV4_PCI_BUSES"].split(",")
    node = int(Path("/sys/bus/pci/devices", buses[rank], "numa_node").read_text())
    allowed = os.sched_getaffinity(0)
    representatives = {}
    for entry in Path(f"/sys/devices/system/node/node{node}").glob("cpu[0-9]*"):
        cpu = int(entry.name[3:])
        if cpu in allowed:
            siblings = (entry / "topology/thread_siblings_list").read_text().strip()
            representatives[siblings] = min(cpu, representatives.get(siblings, cpu))
    cores = sorted(representatives.values())[2:]
    if not cores:
        raise RuntimeError(f"No usable physical cores for rank {rank} on node {node}")
    if "KTV4_LOCALALLOC_ACTIVE" not in os.environ:
        cpus = ",".join(map(str, cores))
        os.environ.update(KTV4_LOCALALLOC_ACTIVE="1", OMP_NUM_THREADS=str(len(cores)),
                          OMP_PROC_BIND="close", OMP_PLACES="cores")
        print("placement", json.dumps(dict(rank=rank,node=node,cores=cores)),flush=True)
        os.execvp("numactl", ["numactl", "--physcpubind="+cpus, "--localalloc", sys.executable, *sys.argv])
