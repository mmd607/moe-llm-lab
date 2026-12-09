"""moelab: mixture-of-experts transformers from scratch, measured against an exact entropy floor.

    python -m moelab benchmark [--quick] [--out docs] [--steps 4000] [--only architecture balance ...]
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .data import DOMAINS  # noqa: E402
from .experiments import STAGES, run  # noqa: E402


def plot(res, path):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    arch = {r["method"]: r for r in res["architecture"]}

    ax = axes[0, 0]
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(arch)))
    for (n, r), c in zip(arch.items(), cols):
        cv = r["curve"][1:]
        ax.plot([p["step"] for p in cv], [p["excess"] for p in cv], "o-", ms=3, color="black" if n.startswith("dense, FFN 512") else c,
                ls="--" if n.startswith("dense") else "-", label=n)
    ax.set_yscale("log"); ax.set_xlabel("training step"); ax.set_ylabel("loss above the entropy floor (nats/token)")
    ax.set_title("(a) Dense vs MoE: excess loss during training"); ax.legend(fontsize=7)

    ax = axes[0, 1]
    moes = [r for n, r in arch.items() if n.startswith("MoE") and "shared" not in n]
    E = [r["cfg"]["n_experts"] for r in moes]
    ax.plot(E, [r["excess"] for r in moes], "o-", color="#2563eb", label="routed experts only")
    sh = arch.get("MoE 1 shared + 32 x 128, top-3")
    if sh:
        ax.scatter([32], [sh["excess"]], marker="*", s=160, color="#dc2626", zorder=3, label="1 shared + 32 routed")
    for n, ls in (("dense, FFN 512", "--"), ("dense, FFN 4096 (8x wider)", ":")):
        ax.axhline(arch[n]["excess"], color="black", ls=ls, lw=1, label=n)
    ax.set_xscale("log", base=2); ax.set_xticks(E, [f"{e} x {r['cfg']['d_expert']}\ntop-{r['cfg']['top_k']}" for e, r in zip(E, moes)])
    ax.set_ylabel("final excess loss (nats/token)")
    ax2 = ax.twinx()
    ax2.plot(E, [r["ms_per_step"] for r in moes], "s:", color="#9ca3af")
    ax2.set_ylabel("ms per training step (grey)", color="#6b7280")
    ax.set_title("(b) Expert granularity at equal active and total size"); ax.legend(fontsize=7, loc="upper left")

    ax = axes[0, 2]
    for r, c in zip(res["balance"], ["#dc2626", "#2563eb", "#7c3aed", "#16a34a"]):
        bc = r["balance_curve"]
        ax.plot([p["step"] for p in bc], [p["load_max_over_mean"] for p in bc], color=c, lw=1.2,
                label=f"{r['method']}  (dropped {r['dropped']:.1%}, excess {r['excess']:.3f})")
    ax.axhline(1, color="black", lw=0.8)
    ax.set_yscale("log"); ax.set_xlabel("training step"); ax.set_ylabel("busiest expert's load / mean load")
    ax.set_title("(c) Load balancing (16 x 256, top-2, capacity 1.25)"); ax.legend(fontsize=7)

    ax = axes[1, 0]
    cap = res["capacity"]
    xs = np.arange(len(cap))
    ax.bar(xs - 0.2, [r["dropped"] for r in cap], 0.4, color="#f59e0b", label="tokens dropped (eval)")
    ax.set_xticks(xs, [str(r["capacity_factor"]) if r["capacity_factor"] is not None else "unlimited" for r in cap])
    ax.set_xlabel("capacity factor (top-1, 8 x 512)"); ax.set_ylabel("fraction of tokens dropped")
    ax2 = ax.twinx()
    ax2.bar(xs + 0.2, [r["excess"] for r in cap], 0.4, color="#2563eb", label="excess loss")
    ax2.set_ylabel("final excess loss (nats/token, blue)", color="#2563eb")
    ax.set_title("(d) Capacity factor: dropped tokens and quality"); ax.legend(fontsize=7, loc="upper right")

    ax = axes[1, 1]
    r = arch["MoE 8 x 512, top-1"]
    A = np.array(r["assign"])                       # (layer, domain, expert)
    li = int(np.argmax(r["mi_domain_expert"]))
    M = A[li] / A[li].sum(1, keepdims=True)
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > 0.5 else "black")
    ax.set_yticks(range(len(DOMAINS)), DOMAINS); ax.set_xticks(range(M.shape[1]), [f"E{j}" for j in range(M.shape[1])])
    mi = r["mi_domain_expert"]
    ax.set_title(f"(e) Which expert each domain uses (8 x 512 top-1, layer {li + 1})\n"
                 f"MI(domain; expert) by layer: " + ", ".join(f"{m:.2f}" for m in mi) + f" bits (max {np.log2(6):.2f})", fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[1, 2]
    up = {r["method"]: r for r in res["upcycle"]}
    half = up["dense, first half"]
    h_steps = half["curve"][-1]["step"]
    ax.plot([p["step"] for p in half["curve"][1:]], [p["excess"] for p in half["curve"][1:]], "o-", ms=3, color="black", label="dense, first half")
    for n, c in (("dense, continued", "#6b7280"), ("upcycled to MoE 8 x 512, top-2", "#dc2626")):
        cv = up[n]["curve"]
        ax.plot([h_steps + p["step"] for p in cv], [p["excess"] for p in cv], "o-", ms=3, color=c, label=n)
    sc = up["MoE 8 x 512, top-2 from scratch"]["curve"][1:]
    ax.plot([p["step"] for p in sc], [p["excess"] for p in sc], "o--", ms=3, color="#2563eb", label="MoE 8 x 512, top-2 from scratch")
    ax.axvline(h_steps, color="black", lw=0.6, ls=":")
    ax.set_yscale("log"); ax.set_xlabel("training step"); ax.set_ylabel("excess loss (nats/token)")
    ax.set_title("(f) Sparse upcycling of a half-trained dense model"); ax.legend(fontsize=7)

    fig.suptitle("Mixture-of-experts transformers (4 layers, d = 192) on a seven-domain mixture with a known entropy floor", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(prog="moelab")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--quick", action="store_true")
    b.add_argument("--out", default="docs")
    b.add_argument("--steps", type=int)
    b.add_argument("--only", nargs="+", choices=STAGES + ["seeds"])
    a = p.parse_args(argv)
    res = run(quick=a.quick, only=a.only, steps=a.steps)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "results.json")
    if a.only and os.path.exists(path):       # merge stages into an earlier run
        with open(path) as f:
            old = json.load(f)
        for st in a.only:
            old[st] = res[st]
            old.setdefault("seconds", {})[st] = res["seconds"][st]
        old["total_seconds"] = sum(old["seconds"].values())
        res = old
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    if all(s in res for s in STAGES):
        plot(res, os.path.join(a.out, "benchmark.png"))
    print(f"total {res['total_seconds']:.0f}s")


if __name__ == "__main__":
    main()
