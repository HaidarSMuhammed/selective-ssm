"""Rebuild every figure from results/. The animation needs selective.pt and lti.pt from record.py."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from experiment import K, SYMBOLS, make_batch
from ssm import style
from ssm.layers import SequenceModel

OUT = Path("results")
LENGTH, ROWS = 128, 10
RIGHT, WRONG = "#0aac23", "#eb6263"
LOOK = {"selective": ("selective SSM", style.BLUE, "-"), "lti": ("SSM, not selective", style.ORANGE, "-"),
        "attention": ("causal attention", style.AQUA, "-"), "lstm": ("LSTM", style.GREY, "--")}


def load(kind):
    model = SequenceModel(kind, SYMBOLS + 2)
    model.load_state_dict(torch.load(OUT / f"{kind}.pt"))
    return model.eval()


@torch.no_grad()
def hero():
    """The first ten sequences of a fresh test stream, twice as long as in training."""
    x, y = make_batch(256, LENGTH, torch.Generator().manual_seed(77))
    answers = {k: load(k)(x)[:, -K:].argmax(-1) for k in ("selective", "lti")}
    score = {k: 100 * (a == y).float().mean().item() for k, a in answers.items()}
    print({k: round(v, 1) for k, v in score.items()}, "% of 256 sequences")
    x, y = x[:ROWS].numpy(), y[:ROWS].numpy()

    fig = plt.figure(figsize=(9.6, 5.0), dpi=200)
    fig.text(0.03, 0.93, "What does a sequence model remember?", fontsize=17, weight="bold")
    fig.text(0.03, 0.88, f"Six symbols hide in {LENGTH} tokens of noise and must be repeated at the end. Training used 64 tokens.",
             fontsize=10, color=style.MUTED)
    stream = fig.add_axes([0.03, 0.12, 0.52, 0.66])
    stream.set(xlim=(-1, LENGTH), ylim=(ROWS - 0.4, -0.6))
    boxes = {"selective": fig.add_axes([0.585, 0.12, 0.18, 0.66]), "lti": fig.add_axes([0.79, 0.12, 0.18, 0.66])}
    for ax in (stream, *boxes.values()):
        ax.set(xticks=[], yticks=[])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    stream.set_title("input stream", fontsize=11)
    for r in range(ROWS):
        stream.plot([0, LENGTH - 1], [r + 0.36] * 2, color=style.GRID, lw=1.2, zorder=0)
    signs = [(p, stream.text(p, r, "ABCDEFGH"[x[r, p]], ha="center", va="center", fontsize=8, weight="bold", color=style.TEXT))
             for r in range(ROWS) for p in range(LENGTH) if x[r, p] < SYMBOLS]
    cursor = stream.axvline(0, color=style.BLUE, lw=1.6)
    cells = []
    for kind, ax in boxes.items():
        ax.set(xlim=(-0.6, K - 0.4), ylim=(ROWS - 0.4, -0.6))
        ax.set_title(LOOK[kind][0], fontsize=11, loc="center")
        for r in range(ROWS):
            for j in range(K):
                a = int(answers[kind][r, j])
                ok = a == y[r, j]
                cells.append((j, ax.text(j, r, "ABCDEFGH"[a] if a < SYMBOLS else "·", ha="center", va="center", fontsize=10,
                                         weight="bold", color="white",
                                         bbox=dict(boxstyle="round,pad=0.25", fc=RIGHT if ok else WRONG, ec="none"))))
    notes = [fig.text(0.675 if k == "selective" else 0.88, 0.055, f"{v:.1f} % right", ha="center", fontsize=11, weight="bold")
             for k, v in score.items()]
    fig.text(0.03, 0.055, "green: correct, red: wrong. Percentages: 256 sequences.", fontsize=9.5, color=style.MUTED)

    frames = []
    steps = list(range(0, LENGTH + 1, 2))
    for t in steps + [LENGTH + 1 + j for j in range(K) for _ in range(3)]:
        cursor.set_xdata([min(t, LENGTH - 0.5)] * 2)
        for p, s in signs:
            s.set_visible(p <= t)
            s.set_alpha(0.6 if t - p > 6 else 1)
        for j, c in cells:
            c.set_visible(t > LENGTH + j)
        for n in notes:
            n.set_visible(t >= LENGTH + K)
        fig.canvas.draw()
        im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        frames.append(im.resize((im.width // 2, im.height // 2), Image.LANCZOS))
    fig.savefig(OUT / "hero.png", dpi=200)
    plt.close(fig)
    palette = frames[-1].quantize(128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    q[0].save(OUT / "hero.gif", save_all=True, append_images=q[1:], duration=[70] * (len(q) - 1) + [3000], loop=0,
              optimize=True)


def copying(res, train_len, out=OUT):
    style.use()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for kind, r in res.items():
        label, colour, dash = LOOK[kind]
        c = np.array([q["curve"] for q in r["runs"]], float).mean(0)
        ax[0].plot(c[:, 0], 100 * c[:, 1], color=colour, ls=dash, label=label)
        ax[1].plot(r["lengths"], 100 * np.array(r["token_acc_mean"]), "o", ls=dash, color=colour, label=label)
    ax[0].set(xlabel="training step", title=f"Token accuracy at length {train_len}, %", ylim=(0, 104))
    ax[1].axvline(train_len, color=style.GREY, lw=1, ls=":")
    ax[1].text(train_len * 0.95, 30, "trained here", fontsize=9, color=style.MUTED, ha="right")
    ax[1].axhline(100 / SYMBOLS, color=style.GREY, lw=1, ls=":")
    ax[1].text(33, 100 / SYMBOLS - 2, "chance", fontsize=9, color=style.MUTED, va="top")
    ax[1].set_xscale("log", base=2)
    ax[1].set(xlabel="sequence length at test time", title="Token accuracy, %", ylim=(0, 104), xticks=r["lengths"],
              xticklabels=r["lengths"])
    ax[0].legend(loc="lower right")
    fig.tight_layout(w_pad=2)
    fig.savefig(out / "copying.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    style.use()
    saved = json.loads((OUT / "metrics.json").read_text())
    copying(saved.get("results", saved), 64)
    if (OUT / "selective.pt").exists():
        hero()
