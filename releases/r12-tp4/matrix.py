"""Inputs and order from the sealed R12 formal HTTP run."""
import json
import os
from pathlib import Path

fixtures = Path(__file__).resolve().parent / "fixtures"
variant = "fixedAD_cross_uds_one_direct_hbm_packed_sum32_super"

def cases():
    smoke = os.environ["R12_MODE"] == "smoke"
    for length in ([128] if smoke else [128, 512, 1024, 125]):
        name = "boundE0" if length == 125 else f"E0_{length}"
        prompt = json.loads((fixtures / f"{name}.json").read_bytes())["prompt_ids"]
        assert len(prompt) == length
        count = 2 if smoke else (10 if length == 125 else 50)
        yield f"warm_{length}", variant, prompt, count, None, False
        yield f"hot_{length}", variant, prompt, count, None, True
        if length == 512:
            yield "repeat_512", variant, prompt, count, None, True
