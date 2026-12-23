"""Selective state-space layer written in plain PyTorch, plus two baselines."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def scan(log_a, bu):
    """Solve h_t = exp(log_a_t) * h_{t-1} + bu_t along dim 1 in O(log T) sequential steps.

    Recursive doubling: after k rounds every position holds the contribution of the
    last 2^k inputs. log_a must be <= 0, so nothing can overflow.
    """
    T = bu.size(1)
    h, la, step = bu, log_a, 1
    while step < T:
        prev = F.pad(h, (0, 0, 0, 0, step, 0))[:, :T]
        h = h + la.exp() * prev
        la = la + F.pad(la, (0, 0, 0, 0, step, 0))[:, :T]
        step *= 2
    return h


class SelectiveSSM(nn.Module):
    """h' = A h + B(x) u with input-dependent step size and B, C (diagonal A).

    selective=False freezes step size, B and C to learned constants, which gives a
    plain linear time-invariant diagonal SSM for ablation.
    """

    def __init__(self, dim, state=16, expand=2, conv=4, selective=True):
        super().__init__()
        self.inner, self.n, self.selective = dim * expand, state, selective
        d = self.inner
        self.inp = nn.Linear(dim, 2 * d)
        self.conv = nn.Conv1d(d, d, conv, groups=d, padding=conv - 1)
        self.log_a = nn.Parameter(torch.log(torch.arange(1, state + 1).float()).repeat(d, 1))
        self.skip = nn.Parameter(torch.ones(d))
        self.out = nn.Linear(d, dim)
        dt = torch.exp(torch.rand(d) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        inv_dt = dt + torch.log(-torch.expm1(-dt))          # inverse softplus
        if selective:
            rank = max(4, dim // 16)
            self.param = nn.Linear(d, rank + 2 * state, bias=False)
            self.dt = nn.Linear(rank, d)
            self.dt.bias.data.copy_(inv_dt)
        else:
            self.dt_const = nn.Parameter(inv_dt)
            self.b = nn.Parameter(torch.randn(state))
            self.cc = nn.Parameter(torch.randn(d, state))

    def forward(self, x):
        B, T, _ = x.shape
        u, gate = self.inp(x).chunk(2, -1)
        u = F.silu(self.conv(u.transpose(1, 2))[..., :T].transpose(1, 2))
        if self.selective:
            p = self.param(u)
            r = p.size(-1) - 2 * self.n
            dt = F.softplus(self.dt(p[..., :r]))
            b, c = p[..., r:r + self.n].unsqueeze(2), p[..., r + self.n:].unsqueeze(2)
        else:
            dt = F.softplus(self.dt_const).expand(B, T, -1)
            b, c = self.b, self.cc
        log_decay = -dt.unsqueeze(-1) * self.log_a.exp()    # (B, T, D, N), always negative
        h = scan(log_decay, dt.unsqueeze(-1) * b * u.unsqueeze(-1))
        y = (h * c).sum(-1) + self.skip * u
        return self.out(y * F.silu(gate))


class CausalAttention(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.h = heads
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class LSTM(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.rnn, self.out = nn.LSTM(dim, 2 * dim, batch_first=True), nn.Linear(2 * dim, dim)

    def forward(self, x):
        return self.out(self.rnn(x)[0])


def sinusoid(T, dim):
    pos = torch.arange(T).float()[:, None]
    f = torch.exp(-math.log(1e4) * torch.arange(0, dim, 2).float() / dim)
    return torch.stack([torch.sin(pos * f), torch.cos(pos * f)], -1).flatten(1)


class SequenceModel(nn.Module):
    def __init__(self, kind, vocab, dim=64, layers=2):
        super().__init__()
        make = {"selective": lambda: SelectiveSSM(dim),
                "lti": lambda: SelectiveSSM(dim, selective=False),
                "attention": lambda: CausalAttention(dim),
                "lstm": lambda: LSTM(dim)}[kind]
        self.kind = kind
        self.emb = nn.Embedding(vocab, dim)
        self.mix = nn.ModuleList(make() for _ in range(layers))
        self.norm = nn.ModuleList(nn.LayerNorm(dim) for _ in range(layers))
        # Attention gets the usual MLP; the recurrent mixers already contain gating.
        self.mlp = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
            for _ in range(layers)) if kind == "attention" else None
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, vocab))

    def forward(self, idx):
        x = self.emb(idx)
        if self.kind == "attention":
            x = x + sinusoid(idx.size(1), x.size(-1))
        for i, (n, m) in enumerate(zip(self.norm, self.mix)):
            x = x + m(n(x))
            if self.mlp is not None:
                x = x + self.mlp[i](x)
        return self.head(x)
