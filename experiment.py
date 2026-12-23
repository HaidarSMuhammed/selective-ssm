"""Selective copying: K symbols are hidden at random positions in a stream of noise
tokens and must be reproduced in order at the end. Solving it needs a layer that can
decide, per input, what to write to memory."""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ssm.layers import SequenceModel

SYMBOLS, NOISE, QUERY = 8, 8, 9
K = 6


def make_batch(bs, T, gen):
    x = torch.full((bs, T + K), NOISE)
    pos = torch.rand(bs, T, generator=gen).topk(K, 1).indices.sort(1).values
    sym = torch.randint(SYMBOLS, (bs, K), generator=gen)
    x.scatter_(1, pos, sym)
    x[:, T:] = QUERY
    return x, sym


@torch.no_grad()
def accuracy(model, T, seed, n=512):
    gen = torch.Generator().manual_seed(seed)
    model.eval()
    hit = [(model(x)[:, -K:].argmax(-1) == y).float() for x, y in (make_batch(64, T, gen) for _ in range(n // 64))]
    model.train()
    hit = torch.cat(hit)
    return hit.mean().item(), hit.all(1).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--train-len", type=int, default=64)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    lengths = [32, 64, 128, 256, 512]
    res = {}
    for kind in ["selective", "lti", "attention", "lstm"]:
        runs = []
        for seed in range(a.seeds):
            torch.manual_seed(seed)
            gen = torch.Generator().manual_seed(100 + seed)
            model = SequenceModel(kind, SYMBOLS + 2)
            opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.steps, pct_start=0.1)
            t0, curve = time.time(), []
            for s in range(1, a.steps + 1):
                x, y = make_batch(64, a.train_len, gen)
                loss = F.cross_entropy(model(x)[:, -K:].flatten(0, 1), y.flatten())
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                if s % 200 == 0:
                    curve.append((s, accuracy(model, a.train_len, 10_000)[0]))
            row = {"seconds": time.time() - t0, "curve": curve,
                   "token_acc": [accuracy(model, L, 20_000)[0] for L in lengths],
                   "sequence_acc": [accuracy(model, L, 20_000)[1] for L in lengths]}
            print(kind, seed, [round(v, 3) for v in row["token_acc"]], f"{row['seconds']:.0f}s", flush=True)
            runs.append(row)
        tok = torch.tensor([r["token_acc"] for r in runs])
        res[kind] = {"params": sum(p.numel() for p in model.parameters()), "lengths": lengths,
                     "token_acc_mean": tok.mean(0).tolist(),
                     "token_acc_min": tok.min(0).values.tolist(), "token_acc_max": tok.max(0).values.tolist(),
                     "runs": runs}
    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    from visualise import copying
    copying(res, a.train_len, out)


if __name__ == "__main__":
    main()
