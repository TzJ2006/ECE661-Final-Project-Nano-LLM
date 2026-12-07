"""Validation loss of the TinyStories checkpoints on the exact 20 batches train.py validates on,
so our AR models' `val` in results/train_logs/ has a reference point. CPU only.

python -m eval.ts_val_loss --data data                 # all checkpoints -> results/ts_val_loss.json
python -m eval.ts_val_loss --data data --models 33M --batches 2   # quick trial
"""
import argparse, json, os

import torch
from transformers import AutoModelForCausalLM

from eval.models import TS
from tinylm.configs import BASE
from tinylm.data import batches

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--models", nargs="+", default=TS)
    ap.add_argument("--batches", type=int, default=20)  # train.py::validate uses 20
    ap.add_argument("--out", default="results/ts_val_loss.json")
    a = ap.parse_args()

    # same call as train.py: seed=1, B=64, T=512 -> identical windows
    it = batches(os.path.join(a.data, "validation.bin"), BASE["batch_size"], BASE["block_size"], seed=1)
    val = [torch.from_numpy(next(it)).long() for _ in range(a.batches)]

    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for name in a.models:
        lm = AutoModelForCausalLM.from_pretrained(f"roneneldan/TinyStories-{name}").eval()
        tot = 0.0
        with torch.no_grad():
            for b in val:
                logits = lm(b[:, :-1]).logits
                tot += torch.nn.functional.cross_entropy(logits.flatten(0, 1), b[:, 1:].flatten()).item()
        res[name] = tot / len(val)
        print(f"TS-{name}: {res[name]:.4f} nats/token", flush=True)
        if a.batches == 20:  # only full runs are written
            json.dump(res, open(a.out, "w"), indent=1)
