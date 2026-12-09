"""Training loop and evaluation: loss against the exact entropy floor, per-domain excess loss, accuracy on
deterministic tokens, and routing statistics (expert load, dropped tokens, expert-domain assignment)."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import DOMAINS
from .model import GPT, Config

SKIP = 16          # the first tokens of a sequence are spent identifying the domain; they are not scored


def device_default():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Data:
    """Pre-generated sequences on the device (uint8 tokens)."""

    def __init__(self, X, H, doms, device):
        self.X = torch.as_tensor(X, dtype=torch.uint8, device=device)
        self.H = torch.as_tensor(H, device=device)
        self.d = torch.as_tensor(doms, device=device)

    def __len__(self):
        return len(self.X)


def _amp(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)


@torch.no_grad()
def evaluate(model: GPT, D: Data, batch=256):
    model.eval()
    dev = D.X.device
    nd = len(DOMAINS)
    loss_d, floor_d, n_d = np.zeros(nd), np.zeros(nd), np.zeros(nd)
    det_ok, det_n = np.zeros(nd), np.zeros(nd)
    moe = model.moe_layers()
    E = moe[0].c.n_experts if moe else 0
    assign = np.zeros((len(moe), nd, E)) if moe else None
    load, dropped = [], []
    for i in range(0, len(D), batch):
        x = D.X[i:i + batch].long()
        h, dom = D.H[i:i + batch], D.d[i:i + batch]
        with _amp(dev):
            logits, _ = model(x[:, :-1])
        logp = F.log_softmax(logits.float(), -1)
        nll = -logp.gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1)
        correct = logits.argmax(-1) == x[:, 1:]
        s = slice(SKIP, None)
        for k in range(nd):
            m = dom == k
            if not m.any():
                continue
            loss_d[k] += float(nll[m][:, s].sum()); floor_d[k] += float(h[m][:, s].sum()); n_d[k] += nll[m][:, s].numel()
            det = h[m][:, s] == 0
            det_ok[k] += float((correct[m][:, s] & det).sum()); det_n[k] += float(det.sum())
        for li, layer in enumerate(moe):
            st = layer.stats
            top1 = st["top1"].view(len(x), -1)[:, SKIP:]
            for k in range(nd):
                m = dom == k
                if m.any():
                    assign[li, k] += torch.bincount(top1[m].reshape(-1), minlength=E).cpu().numpy()
            if i == 0:
                load.append(st["load"].cpu().numpy()); dropped.append(st["dropped"])
    model.train()
    out = dict(loss=float(loss_d.sum() / n_d.sum()), floor=float(floor_d.sum() / n_d.sum()))
    out["excess"] = out["loss"] - out["floor"]
    out["domains"] = {DOMAINS[k]: dict(loss=loss_d[k] / n_d[k], floor=floor_d[k] / n_d[k], excess=(loss_d[k] - floor_d[k]) / n_d[k],
                                       det_acc=det_ok[k] / max(det_n[k], 1)) for k in range(nd)}
    if moe:
        out["assign"] = assign.tolist()                      # (layer, domain, expert) top-1 counts
        frac = assign.sum(1) / assign.sum((1, 2))[:, None]    # (layer, expert) share of tokens by top-1 choice
        out["top1_share"] = frac.tolist()
        out["load_max_over_mean"] = float(np.mean([l.max() * len(l) for l in load]))
        out["dropped"] = float(np.mean(dropped))
        # mutual information between domain and top-1 expert, in bits, averaged over layers
        mi = []
        for li in range(len(moe)):
            p = assign[li] / assign[li].sum()
            pd, pe = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
            nz = p > 0
            mi.append(float((p[nz] * np.log2(p[nz] / (pd @ pe)[nz])).sum()))
        out["mi_domain_expert"] = mi
    return out


def train(cfg: Config, train_data: Data, eval_data: Data, steps=4000, batch=64, lr=1.5e-3, wd=0.1, warmup=200,
          seed=0, log=print, label="", model: GPT | None = None, eval_every=500, curve_eval=None):
    dev = train_data.X.device
    torch.manual_seed(seed)
    model = (model or GPT(cfg)).to(dev)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and "router" not in n]
    other = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and "router" not in n)]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=wd), dict(params=other, weight_decay=0.0)],
                            lr=lr, betas=(0.9, 0.95))
    gen = torch.Generator(device=dev).manual_seed(seed)
    curve, balance_curve, t_train = [], [], 0.0
    curve_eval = curve_eval or eval_data
    for step in range(steps + 1):
        if step % eval_every == 0 or step == steps:
            ev = evaluate(model, curve_eval)
            curve.append(dict(step=step, loss=ev["loss"], excess=ev["excess"],
                              load_max_over_mean=ev.get("load_max_over_mean"), dropped=ev.get("dropped")))
            if log:
                extra = f"  load max/mean {ev['load_max_over_mean']:.2f}  dropped {ev['dropped']:.3f}" if "dropped" in ev else ""
                log(f"    {label} step {step}/{steps}  loss {ev['loss']:.4f}  excess {ev['excess']:.4f}{extra}  ({t_train:.0f}s)")
        if step == steps:
            break
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        f = step / warmup if step < warmup else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup)))
        for g in opt.param_groups:
            g["lr"] = lr * f
        i = torch.randint(0, len(train_data), (batch,), device=dev, generator=gen)
        x = train_data.X[i].long()
        with _amp(dev):
            logits, aux = model(x[:, :-1])
            ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
        loss = ce + aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 and model.moe_layers():
            balance_curve.append(dict(step=step, load_max_over_mean=float(np.mean(
                [float(m.stats["load"].max()) * m.c.n_experts for m in model.moe_layers()]))))
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_train += time.time() - t0
    return model, dict(curve=curve, balance_curve=balance_curve, train_seconds=t_train, ms_per_step=1000 * t_train / max(steps, 1))
