"""A small GPT (RMSNorm, RoPE, SwiGLU) whose feed-forward blocks can be dense or mixture-of-experts.

MoE layer options
    n_experts, top_k, d_expert      routed experts (SwiGLU, hidden size d_expert each), k experts per token
    n_shared                        always-on shared experts (DeepSeekMoE), hidden n_shared * d_expert
    capacity_factor                 tokens per expert are capped at ceil(cf * N * k / E); overflow is dropped
                                    (the token skips the expert and only the residual passes); None = no cap
    routing                         "token" (each token picks its top-k experts) or "expert" (each expert picks
                                    its top-C tokens in the batch: Zhou et al. 2022; not causal, see README)
    balance                         "none", "aux" (Switch load-balancing loss), "bias" (auxiliary-loss-free:
                                    a per-expert bias steers selection only, updated from the observed load)
    z_loss                          coefficient of the router z-loss (ST-MoE)

Experts are evaluated GShard-style: tokens are sorted by expert into an (E, C, d) buffer and run as one batched
matmul, then scattered back weighted by their gates.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int = 48
    d_model: int = 192
    n_layer: int = 4
    n_head: int = 6
    max_len: int = 256
    ffn: str = "dense"             # dense | moe
    d_ff: int = 512                # dense hidden size
    n_experts: int = 8
    top_k: int = 1
    d_expert: int = 512
    n_shared: int = 0
    capacity_factor: float | None = 1.25
    routing: str = "token"         # token | expert
    balance: str = "aux"           # none | aux | bias
    aux_coef: float = 0.01
    z_loss: float = 0.0
    bias_rate: float = 1e-3

    def to_dict(self):
        return dict(self.__dict__)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.h, self.hd = c.n_head, c.d_model // c.n_head
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model, bias=False)
        self.o = nn.Linear(c.d_model, c.d_model, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = rope(q, cos[:T], sin[:T]), rope(k, cos[:T], sin[:T])
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class SwiGLU(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.w13 = nn.Linear(d, 2 * h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        a, b = self.w13(x).chunk(2, -1)
        return self.w2(F.silu(a) * b)


class MoE(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        E, d, h = c.n_experts, c.d_model, c.d_expert
        self.router = nn.Linear(d, E, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.w13 = nn.Parameter(torch.empty(E, d, 2 * h))
        self.w2 = nn.Parameter(torch.empty(E, h, d))
        nn.init.uniform_(self.w13, -1 / math.sqrt(d), 1 / math.sqrt(d))
        nn.init.uniform_(self.w2, -1 / math.sqrt(h), 1 / math.sqrt(h))
        self.shared = SwiGLU(d, c.n_shared * h) if c.n_shared else None
        self.register_buffer("bias", torch.zeros(E))          # auxiliary-loss-free balancing
        self.stats = {}

    def experts(self, buf):
        """buf: (E, C, d) -> (E, C, d)."""
        a, b = torch.bmm(buf, self.w13).chunk(2, -1)
        return torch.bmm(F.silu(a) * b, self.w2)

    def forward(self, x):
        c = self.c
        B, T, d = x.shape
        xf = x.reshape(-1, d)
        N, E, k = xf.shape[0], c.n_experts, c.top_k
        logits = self.router(xf).float()
        probs = logits.softmax(-1)
        aux = logits.new_zeros(())
        if c.z_loss:
            aux = aux + c.z_loss * torch.logsumexp(logits, -1).pow(2).mean()

        if c.routing == "expert":
            C = max(1, int(math.ceil(N * k / E)))
            gate, tok = probs.t().topk(C, dim=1)                       # (E, C): each expert's chosen tokens
            out = self.experts(xf[tok]) * gate.unsqueeze(-1).to(x.dtype)
            y = torch.zeros_like(xf).index_add_(0, tok.reshape(-1), out.reshape(-1, d))
            load = torch.zeros(E, device=x.device) + C
            covered = torch.zeros(N, device=x.device).index_add_(0, tok.reshape(-1), torch.ones(E * C, device=x.device))
            self.stats = dict(load=(load / load.sum()).detach(), dropped=float((covered == 0).float().mean()),
                              top1=probs.argmax(-1).detach())
        else:
            sel_scores = probs + self.bias if c.balance == "bias" else probs
            _, idx = sel_scores.topk(k, dim=-1)                        # (N, k)
            gate = probs.gather(1, idx)
            if k > 1:
                gate = gate / gate.sum(-1, keepdim=True)
            e_flat = idx.reshape(-1)                                   # assignment a = token * k + j
            counts = torch.bincount(e_flat, minlength=E)
            order = torch.sort(e_flat, stable=True).indices            # token order kept within each expert
            start = torch.cumsum(counts, 0) - counts
            pos = torch.empty_like(e_flat)
            pos[order] = torch.arange(N * k, device=x.device) - start[e_flat[order]]
            C = int(counts.max()) if c.capacity_factor is None else max(1, int(math.ceil(c.capacity_factor * N * k / E)))
            keep = pos < C
            a_idx = torch.nonzero(keep).squeeze(1)
            slot = e_flat[a_idx] * C + pos[a_idx]
            tok = a_idx // k
            buf = xf.new_zeros(E * C, d).index_copy_(0, slot, xf[tok])
            out = self.experts(buf.view(E, C, d)).reshape(E * C, d)
            g = gate.reshape(-1)[a_idx].unsqueeze(-1).to(x.dtype)
            y = torch.zeros_like(xf).index_add_(0, tok, out[slot] * g)
            load = counts.float() / (N * k)
            if c.balance == "aux" and self.training:
                # Switch Transformer: E * sum_i f_i P_i, with f_i the fraction of assignments to expert i
                aux = aux + c.aux_coef * E * (load * probs.mean(0)).sum()
            if c.balance == "bias" and self.training:
                with torch.no_grad():
                    self.bias += c.bias_rate * torch.sign(1.0 / E - load)
            self.stats = dict(load=load.detach(), dropped=float(1 - keep.float().mean()), top1=idx[:, 0].detach())

        if self.shared is not None:
            y = y + self.shared(xf)
        return y.view(B, T, d), aux


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.n1, self.n2 = RMSNorm(c.d_model), RMSNorm(c.d_model)
        self.attn = Attention(c)
        self.moe = c.ffn == "moe"
        self.ffn = MoE(c) if self.moe else SwiGLU(c.d_model, c.d_ff)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        if self.moe:
            y, aux = self.ffn(self.n2(x))
        else:
            y, aux = self.ffn(self.n2(x)), x.new_zeros(())
        return x + y, aux


class GPT(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d_model)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.norm = RMSNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab, bias=False)
        self.head.weight = self.emb.weight
        nn.init.normal_(self.emb.weight, std=0.02)
        hd = c.d_model // c.n_head
        inv = 1.0 / 10000 ** (torch.arange(0, hd, 2).float() / hd)
        ang = torch.outer(torch.arange(c.max_len).float(), inv)
        self.register_buffer("cos", ang.cos(), persistent=False)
        self.register_buffer("sin", ang.sin(), persistent=False)

    def forward(self, idx):
        x = self.emb(idx)
        aux = x.new_zeros((), dtype=torch.float32)
        for b in self.blocks:
            x, a = b(x, self.cos, self.sin)
            aux = aux + a
        return self.head(self.norm(x)), aux

    def moe_layers(self):
        return [b.ffn for b in self.blocks if b.moe]


def count_params(model: GPT):
    """(total, active per token) parameter counts; embeddings counted once (tied)."""
    total = sum(p.numel() for p in model.parameters())
    active = total
    for m in model.moe_layers():
        c = m.c
        per_expert = (m.w13.numel() + m.w2.numel()) // c.n_experts
        active -= per_expert * (c.n_experts - c.top_k)
    return total, active


def upcycle(dense: GPT, c: Config) -> GPT:
    """Sparse upcycling (Komatsuzaki et al. 2023): every expert starts as a copy of the dense FFN."""
    assert dense.c.d_ff == c.d_expert
    moe = GPT(c)
    sd = {k: v for k, v in dense.state_dict().items() if ".ffn." not in k}
    moe.load_state_dict(sd, strict=False)
    for bd, bm in zip(dense.blocks, moe.blocks):
        w1, w3 = bd.ffn.w13.weight.data.chunk(2, 0)             # (h, d) each
        w13 = torch.cat([w1, w3], 0).t()                        # (d, 2h)
        bm.ffn.w13.data.copy_(w13.unsqueeze(0).expand_as(bm.ffn.w13))
        bm.ffn.w2.data.copy_(bd.ffn.w2.weight.data.t().unsqueeze(0).expand_as(bm.ffn.w2))
    return moe
