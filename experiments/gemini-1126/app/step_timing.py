import json
import os
from collections import defaultdict
from pathlib import Path
from time import perf_counter

enabled = os.environ.get("KTV4_TIMING") == "1"
durations = defaultdict(float)


def call(name, fn, *args, **kwargs):
    start = perf_counter()
    try:
        return fn(*args, **kwargs)
    finally:
        durations[name] += perf_counter()-start


def wrap(name, fn):
    if not enabled:
        return fn
    def timed(*args, **kwargs):
        return call(name, fn, *args, **kwargs)
    return timed


def record(directory, command, total):
    row = dict(command=command["id"],position=command["position"],worker_s=total,host_s=dict(durations))
    with (Path(directory)/("timing-"+os.environ["LOCAL_RANK"]+".jsonl")).open("a") as out:
        out.write(json.dumps(row)+"\n")
    durations.clear()
