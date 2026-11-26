"""One loopback SSE timing request to KTV4's four real worker processes."""
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import mkdtemp

from request_once import PROMPT, COUNT, measure

ROOT = Path.cwd()
RUN = ROOT / "candidate/run"
MODEL = Path(os.environ["KTV4_MODEL_PATH"])
WORKER = ROOT / "candidate/app/worker.py"


def main():
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(MODEL/"tokenizer.json"))
    assert (MODEL/".verified").read_text().strip() == "a037dcf99003c6a46cb12b30d83ffb5519e5fa3f"
    old = [p for p in RUN.glob("*.json")]
    if old:
        archived = Path(mkdtemp(dir=RUN,prefix="previous-"))
        for p in old:
            p.rename(archived/p.name)
    session = str(time.time_ns())
    env = dict(os.environ, KTV4_SESSION=session, DEEPSEEK_MAX_SEQ_LEN="2048")
    def check_workers():
        if process.poll() is not None:
            raise RuntimeError(f"workers exited {process.returncode}")
        for path in RUN.glob("worker_error_rank*.json"):
            raise RuntimeError(path.read_text()[:1500])
    def rpc(step, generated):
        key = f"{session}-{step}"
        msg = dict(action="forward",id=key,position=0 if not step else len(PROMPT)+step-1,
                   tokens=PROMPT if not step else generated[-1:],history=PROMPT+generated,
                   output_history=generated,sampling=dict(temperature=0, seed=0, mask_eos=True,
                                                          generated_count=step))
        tmp = RUN/"command.tmp"
        tmp.write_text(json.dumps(msg))
        tmp.replace(RUN/"command.json")
        result = RUN/f"result_{key}.json"
        expires = time.monotonic()+1150
        while not result.exists():
            check_workers()
            if time.monotonic()>expires:
                raise TimeoutError(f"no result for step {step}")
            time.sleep(.01)
        return int(json.loads(result.read_text())["token_id"])

    def warmup_rpc(rep, step, generated):
        key = f"{session}-warmup-{rep}-{step}"
        msg = dict(action="forward",id=key,position=0 if not step else len(PROMPT)+step-1,
                   tokens=PROMPT if not step else generated[-1:],history=PROMPT+generated,
                   output_history=generated,sampling=dict(temperature=0, seed=0, mask_eos=True,
                                                          generated_count=step))
        tmp = RUN/"command.tmp"
        tmp.write_text(json.dumps(msg))
        tmp.replace(RUN/"command.json")
        result = RUN/f"result_{key}.json"
        expires = time.monotonic()+1400
        while not result.exists():
            check_workers()
            if time.monotonic()>expires:
                raise TimeoutError(f"no warmup result for rep={rep} step={step}")
            time.sleep(.01)
        return int(json.loads(result.read_text())["token_id"])

    errors = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                assert body["prompt"]==PROMPT and body["max_tokens"]==COUNT
                self.send_response(200)
                self.send_header("Content-Type","text/event-stream")
                self.end_headers()
                def send(data):
                    self.wfile.write(("data: "+data+"\n\n").encode())
                    self.wfile.flush()
                generated=[]
                for i in range(COUNT):
                    token=rpc(i,generated)
                    generated.append(token)
                    send(json.dumps({"choices":[{"token_ids":[token],"text":""}]}))
                send(json.dumps({"choices":[],"usage":{"prompt_tokens":len(PROMPT),"completion_tokens":COUNT}}))
                send("[DONE]")
            except Exception as exc:
                errors.append(repr(exc))
                print("REQUEST_ERROR",repr(exc),flush=True)
    with (ROOT/"worker.log").open("w") as log:
        process = subprocess.Popen([sys.executable,"-m","torch.distributed.run","--standalone",
                                    "--nproc-per-node=4",str(WORKER)],env=env,
                                   stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            start=time.monotonic()
            while len(list(RUN.glob("rank[0-3].json"))) != 4:
                check_workers()
                if time.monotonic()-start>2400:
                    raise TimeoutError("worker startup")
                time.sleep(1)
            ranks=[json.loads((RUN/f"rank{i}.json").read_text()) for i in range(4)]
            assert all(r["session"]==session and r["layers"]==43 and r["rank"]==i for i,r in enumerate(ranks))
            ready_s=time.monotonic()-start
            print(f"READY {ready_s:.3f}s",flush=True)
            warmup_repeats = int(os.environ.get("KTV4_WARMUP_REPEATS", "0"))
            warmup_s = 0.0
            if warmup_repeats > 0:
                warm_started = time.monotonic()
                for rep in range(warmup_repeats):
                    generated = [warmup_rpc(rep, 0, [])]
                    for step in range(1, COUNT):
                        generated.append(warmup_rpc(rep, step, generated))
                warmup_s = time.monotonic() - warm_started
                print(f"WARMUP {warmup_s:.3f}s repeats={warmup_repeats}",flush=True)
            with HTTPServer(("127.0.0.1",0),Handler) as http:
                thread=threading.Thread(target=http.handle_request,daemon=True)
                thread.start()
                result=measure(f"http://127.0.0.1:{http.server_port}/v1/completions")
                thread.join(5)
                assert not errors
            result["tail40_s"]=(result["arrivals_s"][-1]-result["arrivals_s"][-41])/40
            result.update(ready_s=ready_s,warmup_s=warmup_s,warmup_repeats=warmup_repeats,transport="loopback SSE to KTV4 resident file RPC; vLLM frontend excluded",
                          phase="first request after ready",ranks=ranks,
                          text=tokenizer.decode(result["generated_ids"]),prompt_text=tokenizer.decode(PROMPT))
            (ROOT/"request-result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
            print("MEASURED",result["ttft_s"],result["tpot_s"],flush=True)
        finally:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try: process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL)
                    process.wait()


if __name__=="__main__":
    main()
