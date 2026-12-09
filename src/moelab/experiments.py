"""The benchmark behind the README.

    architecture   dense vs MoE at matched active compute, and expert granularity (8 x 512 ... 64 x 64)
    balance        no balancing vs Switch aux loss vs aux + z-loss vs auxiliary-loss-free bias
    capacity       capacity factor sweep for top-1 routing: dropped tokens vs quality
    routing        expert-choice routing, and a causality test for every router
    upcycle        sparse upcycling of a half-trained dense model vs continuing dense vs MoE from scratch
"""
from __future__ import annotations

import copy
import time

import torch

from .data import make_dataset
from .model import GPT, Config, count_params, upcycle
from .train import Data, device_default, evaluate, train

STAGES = ["architecture", "balance", "capacity", "routing", "upcycle"]


def moe(E, k, h, **kw):
    return Config(ffn="moe", n_experts=E, top_k=k, d_expert=h, **kw)


ARCH = [("dense, FFN 512", Config(ffn="dense", d_ff=512)),
        ("dense, FFN 4096 (8x wider)", Config(ffn="dense", d_ff=4096)),
        ("MoE 8 x 512, top-1", moe(8, 1, 512)),
        ("MoE 16 x 256, top-2", moe(16, 2, 256)),
        ("MoE 32 x 128, top-4", moe(32, 4, 128)),
        ("MoE 64 x 64, top-8", moe(64, 8, 64)),
        ("MoE 1 shared + 32 x 128, top-3", moe(32, 3, 128, n_shared=1))]
BALANCE = [("no balancing", moe(16, 2, 256, balance="none")),
           ("Switch aux loss", moe(16, 2, 256)),
           ("aux loss + z-loss", moe(16, 2, 256, z_loss=1e-3)),
           ("aux-loss-free bias", moe(16, 2, 256, balance="bias"))]
CAPACITY = [0.5, 1.0, 1.25, 2.0, None]
SEED_ROWS = ["dense, FFN 512", "dense, FFN 4096 (8x wider)", "MoE 8 x 512, top-1", "MoE 16 x 256, top-2", "MoE 64 x 64, top-8"]


@torch.no_grad()
def causality_test(model: GPT, D: Data, t0=64, batch=128, seed=0):
    """Re-randomise every token after position t0 in every sequence of a batch and measure how much the
    predictions at positions <= t0 move. A causal model gives exactly zero."""
    model.eval()
    x = D.X[:batch].long()[:, :-1]
    g = torch.Generator(device=x.device).manual_seed(seed)
    x2 = x.clone()
    x2[:, t0 + 1:] = torch.randint(0, 48, x2[:, t0 + 1:].shape, device=x.device, generator=g)
    with torch.autocast("cuda", enabled=False):
        a = model(x)[0].log_softmax(-1)[:, :t0 + 1]
        b = model(x2)[0].log_softmax(-1)[:, :t0 + 1]
    d = (a - b).abs().amax(-1)
    model.train()
    return dict(max_abs_dlogp=float(d.max()), frac_positions_changed=float((d > 1e-4).float().mean()))


def run(quick=False, device=None, log=print, only=None, steps=None):
    dev = device or device_default()
    t_all = time.time()
    n_train, n_eval, T = (2000, 256, 128) if quick else (200_000, 2048, 128)
    S = steps or (60 if quick else 4000)
    ev_every = max(1, S // 8)
    t0 = time.time()
    tr = Data(*make_dataset(n_train, T, seed=0), dev)
    te = Data(*make_dataset(n_eval, T, seed=1), dev)
    log(f"data: {n_train} train / {n_eval} eval sequences of {T} tokens ({time.time() - t0:.0f}s)")
    res = dict(config=dict(n_train=n_train, n_eval=n_eval, seq_len=T, steps=S, batch=64, device=str(dev)), seconds={})
    stages = only or STAGES
    cache = {}

    def fit(name, cfg, steps=S, model=None, lr=1.5e-3, warmup=200, keep=False, seed=0):
        c = copy.deepcopy(cfg)
        m, info = train(c, tr, te, steps=steps, log=log, label=name, model=model, lr=lr, warmup=min(warmup, steps // 4 or 1), seed=seed,
                        eval_every=ev_every if steps == S else max(1, steps // 4))
        ev = evaluate(m, te)
        tot, act = count_params(m)
        row = dict(method=name, cfg=c.to_dict(), params_total=tot, params_active=act, **info, **ev)
        if m.moe_layers() or c.ffn == "dense":
            row["causality"] = causality_test(m, te)
        log(f"  {name:34s} excess {ev['excess']:.4f}  loss {ev['loss']:.4f}  params {tot / 1e6:.2f}M / active {act / 1e6:.2f}M  "
            f"{info['ms_per_step']:.1f} ms/step" + (f"  dropped {ev['dropped']:.3f}  MI {sum(ev['mi_domain_expert']) / len(ev['mi_domain_expert']):.2f} bits" if "dropped" in ev else ""))
        if keep:
            return row, m
        del m
        torch.cuda.empty_cache() if dev.type == "cuda" else None
        return row

    if "architecture" in stages:
        t0 = time.time(); log("== architecture: dense vs MoE, expert granularity")
        res["architecture"] = [fit(n, c) for n, c in ARCH]
        cache["MoE 16 x 256, top-2"] = next(r for r in res["architecture"] if r["method"] == "MoE 16 x 256, top-2")
        cache["MoE 8 x 512, top-1"] = next(r for r in res["architecture"] if r["method"] == "MoE 8 x 512, top-1")
        res["seconds"]["architecture"] = time.time() - t0
    if "balance" in stages:
        t0 = time.time(); log("== balance: load balancing")
        rows = []
        for n, c in BALANCE:
            if n == "Switch aux loss" and "MoE 16 x 256, top-2" in cache:
                rows.append(dict(cache["MoE 16 x 256, top-2"], method=n))
            else:
                rows.append(fit(n, c))
        res["balance"] = rows
        res["seconds"]["balance"] = time.time() - t0
    if "capacity" in stages:
        t0 = time.time(); log("== capacity: top-1 capacity factor")
        rows = []
        for cf in CAPACITY:
            n = f"capacity factor {cf if cf is not None else 'unlimited'}"
            if cf == 1.25 and "MoE 8 x 512, top-1" in cache:
                rows.append(dict(cache["MoE 8 x 512, top-1"], method=n, capacity_factor=cf))
            else:
                r = fit(n, moe(8, 1, 512, capacity_factor=cf)); r["capacity_factor"] = cf; rows.append(r)
        res["capacity"] = rows
        res["seconds"]["capacity"] = time.time() - t0
    if "routing" in stages:
        t0 = time.time(); log("== routing: expert choice")
        res["routing"] = [fit("expert choice, 16 x 256, k = 2", moe(16, 2, 256, routing="expert", balance="none")),
                          fit("token choice, 16 x 256, top-2, no capacity limit", moe(16, 2, 256, capacity_factor=None))]
        res["seconds"]["routing"] = time.time() - t0
    if "upcycle" in stages:
        t0 = time.time(); log("== upcycle: sparse upcycling")
        half = S // 2
        dense_cfg = Config(ffn="dense", d_ff=512)
        r_half, m_half = fit("dense, first half", dense_cfg, steps=half, keep=True)
        moe_cfg = moe(8, 2, 512)
        rows = [r_half,
                fit("dense, continued", dense_cfg, steps=half, model=copy.deepcopy(m_half), lr=1e-3, warmup=100),
                fit("upcycled to MoE 8 x 512, top-2", moe_cfg, steps=half, model=upcycle(m_half, moe_cfg), lr=1e-3, warmup=100),
                fit("MoE 8 x 512, top-2 from scratch", moe_cfg)]
        res["upcycle"] = rows
        res["seconds"]["upcycle"] = time.time() - t0
    if "seeds" in stages:
        t0 = time.time(); log("== seeds: repeat the key architecture rows with two more seeds")
        rows = []
        extra = [("no balancing", BALANCE[0][1]), ("aux-loss-free bias", BALANCE[3][1]),
                 ("expert choice, 16 x 256, k = 2", moe(16, 2, 256, routing="expert", balance="none")),
                 ("capacity factor 0.5", moe(8, 1, 512, capacity_factor=0.5))]
        for seed in (1, 2):
            for n, c in [(n, c) for n, c in ARCH if n in SEED_ROWS] + extra:
                r = fit(f"{n} (seed {seed})", c, seed=seed)
                rows.append(dict(r, base=n, seed=seed))
        res["seeds"] = rows
        res["seconds"]["seeds"] = time.time() - t0
    res["total_seconds"] = sum(res["seconds"].values())
    res["wall_seconds"] = time.time() - t_all
    return res
