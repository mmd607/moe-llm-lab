import math

import numpy as np
import pytest
import torch

from moelab.data import DOMAINS, Generator, make_dataset
from moelab.model import GPT, Config, count_params, upcycle
from moelab.train import Data, evaluate, train


def test_entropy_floor_matches_empirical_markov_entropy():
    g = Generator(0)
    X, H, _ = g.batch(400, 128, domains=[0] * 400)
    # empirical conditional entropy of next symbol given current, from counts
    c = np.zeros((48, 48))
    for row in X:
        np.add.at(c, (row[:-1], row[1:]), 1)
    p = c / c.sum(1, keepdims=True).clip(1)
    emp = -(c[c > 0] * np.log(p[c > 0])).sum() / c.sum()
    assert abs(emp - H.mean()) < 0.02


def test_deterministic_tokens_are_correct():
    g = Generator(1)
    X, H, _ = g.batch(6, 64, domains=[2, 3, 4, 2, 3, 4])
    for row in X:
        s = list(row)
        if s[0] == 32:  # sort: "#", digits, ":", sorted digits, ";"
            j = s.index(30)
            assert s[j + 1:j + 1 + (j - 1)] == sorted(s[1:j])
        if s[0] == 29:  # reverse
            j = s.index(30)
            assert s[j + 1:2 * j] == s[1:j][::-1]
        if s[3] == 26:  # addition, answer least-significant digit first
            a, b = int("".join(map(str, s[0:3]))), int("".join(map(str, s[4:7])))
            assert int("".join(map(str, s[8:12]))[::-1]) == a + b
    assert (H >= 0).all() and (H[:, :] <= math.log(26) + 1).all()


def _x(B=4, T=32):
    torch.manual_seed(0)
    return torch.randint(0, 48, (B, T))


@pytest.mark.parametrize("kw", [dict(top_k=1), dict(top_k=2, n_experts=16, d_expert=32), dict(top_k=4, n_experts=32, d_expert=16, n_shared=1),
                                dict(routing="expert", top_k=2), dict(balance="bias", top_k=2), dict(capacity_factor=None, top_k=2, z_loss=1e-3)])
def test_moe_variants_forward_backward(kw):
    c = Config(d_model=48, n_head=4, n_layer=2, ffn="moe", **{"d_expert": 64, **kw})
    m = GPT(c)
    logits, aux = m(_x())
    assert logits.shape == (4, 32, 48)
    (logits.logsumexp(-1).mean() + aux).backward()
    assert m.blocks[0].ffn.w13.grad.abs().sum() > 0
    assert m.blocks[0].ffn.router.weight.grad is not None


def test_moe_without_capacity_equals_explicit_per_token_computation():
    c = Config(d_model=32, n_head=4, n_layer=1, ffn="moe", n_experts=4, top_k=2, d_expert=16, capacity_factor=None)
    layer = GPT(c).blocks[0].ffn
    x = torch.randn(2, 5, 32)
    y, _ = layer(x)
    xf = x.reshape(-1, 32)
    p = layer.router(xf).softmax(-1)
    g, idx = p.topk(2, -1)
    g = g / g.sum(-1, keepdim=True)
    ref = torch.zeros_like(xf)
    for t in range(len(xf)):
        for j in range(2):
            e = idx[t, j]
            a, b = (xf[t] @ layer.w13[e]).chunk(2)
            ref[t] += g[t, j] * ((torch.nn.functional.silu(a) * b) @ layer.w2[e])
    assert torch.allclose(y.reshape(-1, 32), ref, atol=1e-5)


def test_capacity_drops_overflow_tokens():
    c = Config(d_model=32, n_head=4, n_layer=1, ffn="moe", n_experts=4, top_k=1, d_expert=16, capacity_factor=0.5)
    layer = GPT(c).blocks[0].ffn
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[0] = 1.0                # route (almost) everything to expert 0
    x = torch.rand(1, 64, 32) + 0.1
    layer(x)
    assert layer.stats["dropped"] >= 0.5          # expert 0 can take only 0.5 * 64 / 4 = 8 of 64 tokens


def test_upcycled_model_matches_dense_at_initialisation():
    dense = GPT(Config(d_model=48, n_head=4, n_layer=2, ffn="dense", d_ff=64))
    moe = upcycle(dense, Config(d_model=48, n_head=4, n_layer=2, ffn="moe", n_experts=4, top_k=2, d_expert=64, capacity_factor=None))
    x = _x()
    assert torch.allclose(dense(x)[0], moe(x)[0], atol=1e-5)


def test_param_counts():
    c = Config(ffn="moe", n_experts=8, top_k=1, d_expert=512)
    tot, act = count_params(GPT(c))
    dense_tot, dense_act = count_params(GPT(Config(ffn="dense", d_ff=512)))
    assert act == dense_tot + 4 * 192 * 8          # same active FFN; plus the routers
    assert tot - dense_tot == 4 * (7 * 3 * 192 * 512 + 192 * 8)


def test_training_beats_unigram_and_reports_routing():
    X, H, d = make_dataset(800, 64, seed=0)
    Xe, He, de = make_dataset(120, 64, seed=1)
    dev = torch.device("cpu")
    c = Config(d_model=64, n_head=4, n_layer=2, ffn="moe", n_experts=4, top_k=2, d_expert=64)
    _, info = train(c, Data(X, H, d, dev), Data(Xe, He, de, dev), steps=150, batch=32, lr=3e-3, warmup=20, log=None, eval_every=150)
    assert info["curve"][-1]["loss"] < info["curve"][0]["loss"] - 1.0
    m, _ = train(c, Data(X, H, d, dev), Data(Xe, He, de, dev), steps=1, batch=8, log=None, eval_every=1)
    ev = evaluate(m, Data(Xe, He, de, dev))
    assert set(ev["domains"]) == set(DOMAINS) and len(ev["mi_domain_expert"]) == 2
