"""Measure one 15 -> 8 completion at the local OpenAI-compatible SSE endpoint."""
import argparse
import json
import time
from urllib.request import Request, urlopen

PROMPT = [65106,295,834,4521,10175,3939,270,12709,9238,8295,2184,50112,4343,4316,16]


PROMPT=(PROMPT*35)[:512]
COUNT=50

def measure(url):
    params = dict(model="deepseek-v4-flash", prompt=PROMPT, max_tokens=COUNT,
                  min_tokens=COUNT, temperature=0, seed=0, stream=True, return_token_ids=True,
                  stream_options={"include_usage": True})
    req = Request(url, json.dumps(params).encode(), {"Content-Type":"application/json"})
    start = time.perf_counter()
    arrivals, ids, pieces = [], [], []
    usage, done = None, False
    with urlopen(req, timeout=1200) as response:
        for line in response:
            elapsed = time.perf_counter() - start
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            event = json.loads(payload)
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                tokens = choice.get("token_ids") or []
                if tokens:
                    arrivals.extend([elapsed] * len(tokens))
                    ids.extend(tokens)
                pieces.append(choice.get("text") or "")
    if not done or len(ids) != COUNT or not usage or usage.get("prompt_tokens") != len(PROMPT) or usage.get("completion_tokens") != COUNT:
        raise ValueError(f"Incomplete SSE observation: done={done}, IDs={ids}, usage={usage}")
    return dict(prompt_ids=PROMPT, generated_ids=ids, text="".join(pieces),
                arrivals_s=arrivals, ttft_s=arrivals[0], tpot_s=(arrivals[-1]-arrivals[0])/(COUNT-1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/completions")
    print(json.dumps(measure(parser.parse_args().url), ensure_ascii=False))
