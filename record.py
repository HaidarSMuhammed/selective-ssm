"""Retrain the selective and the frozen SSM of experiment.py (seed 1) and keep the weights for visualise.py."""
import torch
import torch.nn.functional as F

from experiment import SYMBOLS, accuracy, make_batch
from ssm.layers import SequenceModel

for kind in ("selective", "lti"):
    torch.manual_seed(1)
    gen = torch.Generator().manual_seed(101)
    model = SequenceModel(kind, SYMBOLS + 2)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=2000, pct_start=0.1)
    for s in range(1, 2001):
        x, y = make_batch(64, 64, gen)
        loss = F.cross_entropy(model(x)[:, -y.size(1):].flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if s % 200 == 0:
            print(kind, s, f"{accuracy(model, 64, 10_000)[0]:.3f}", flush=True)
    print(kind, [round(accuracy(model, L, 20_000)[0], 3) for L in (32, 64, 128, 256, 512)], flush=True)
    torch.save(model.state_dict(), f"results/{kind}.pt")
