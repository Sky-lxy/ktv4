import hashlib
import json
import tarfile
from pathlib import Path
p=Path(__file__).resolve().parent
paths=[f for name in ("latest-*","summary.json","resources.jsonl","check_ops.log","topology.txt","devices-final.txt","sequence.log") for f in p.glob(name)]
for pointer in p.glob("latest-*"):
    r=Path(pointer.read_text().strip())
    paths += [f for f in r.iterdir() if f.is_file() and f.suffix in {".log",".json",".txt"}]
    paths += [f for f in (r/"candidate/run").iterdir() if f.is_file()]
with tarfile.open(p/"evidence.tgz","w:gz") as tar:
    for path in paths:tar.add(path,arcname=path.relative_to(p))
(p/"evidence.sha256").write_text(hashlib.sha256((p/"evidence.tgz").read_bytes()).hexdigest()+"  evidence.tgz\n")
