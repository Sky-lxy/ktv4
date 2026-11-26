"""Extend only the diagnostic copy to replay both reductions at identical positions and IDs."""
import sys
from pathlib import Path
work=Path(sys.argv[1])
def change(path,pairs):
    s=path.read_text()
    for old,new in pairs:
        assert s.count(old)==1,old
        s=s.replace(old,new)
    path.write_text(s)

change(work/'candidate/app/runtime.py',[
("    cpu_group = dist.new_group", "    model._profile_group = dist.new_group(backend='gloo')\n    cpu_group = dist.new_group"),
("    if position == 0:\n        reset_cache", """    if position == 0:
        for layer in model.layers:
            layer.ffn._gloo = model._profile_group if "-gloo-" in command["id"] else None
        reset_cache""")])
change(work/"resident_request.py",[
("            print(\"MEASURED\"", """            reference = result["generated_ids"]
            old_session = session
            session = old_session + "-gloo"
            comparison = []
            for step in range(COUNT):
                comparison.append(rpc(step, reference[:step]))
            (ROOT/"gloo-replay.json").write_text(json.dumps(dict(ids=comparison,teacher_ids=reference)))
            session = old_session
            print("MEASURED\"""")])

change(work/"candidate/app/step_timing.py",[
("durations = defaultdict(float)", "durations = defaultdict(float)\nexpert_calls = []"),
("        durations[name] += perf_counter()-start", "        elapsed = perf_counter()-start\n        durations[name] += elapsed\n        if name == 'cpu_expert':\n            expert_calls.append(elapsed)"),
("host_s=dict(durations)", "host_s=dict(durations),expert_calls_s=expert_calls"),
("    durations.clear()", "    durations.clear()\n    expert_calls.clear()")])