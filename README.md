# moelab: mixture-of-experts transformers from scratch, measured against an exact loss floor

A mixture-of-experts (MoE) layer replaces a transformer's feed-forward block with many expert networks, plus a router that sends each token to a few of them. Total parameters grow with the number of experts, while compute per token stays that of one small FFN. Real MoE models (Switch, GShard, Mixtral, DeepSeek-V3) have to pick a router, cap how many tokens an expert may take, keep the experts evenly loaded, and decide how many experts to use and how big. This repository implements those choices in PyTorch and measures each one on a task whose best possible loss is known exactly.

**What is implemented** (`src/moelab/model.py`):

| Piece | Implemented as |
|---|---|
| Token-choice routing (Switch / GShard) | softmax router, top-k experts per token, gates renormalised over the chosen k |
| Capacity and token dropping | each expert takes at most `capacity_factor × tokens × k / E` tokens; the rest skip the layer through the residual. Dispatch goes through a GShard-style (E, C, d) buffer and one batched matmul for all experts |
| Expert-choice routing (Zhou et al. 2022) | each expert picks its top-C tokens; perfectly balanced by construction |
| Load balancing | none; Switch auxiliary loss (coefficient 0.01); router z-loss (10⁻³); auxiliary-loss-free bias (DeepSeek-V3): a per-expert bias added only for selection, nudged after every step towards the under-used experts |
| Fine-grained and shared experts (DeepSeekMoE) | E experts of width 4096 / E with top-(E / 8), so active and total parameters stay fixed; optionally an always-on shared expert |
| Sparse upcycling (Komatsuzaki et al. 2023) | every expert initialised as a copy of a trained dense FFN, the router from scratch |

**The task: seven synthetic domains with an exact entropy floor** (`src/moelab/data.py`). Each 128-token sequence comes from one of seven domains. There is no domain tag: the model has to infer the domain from context. All domains share a 48-token vocabulary.

- **markov-A, markov-B**: two order-1 Markov chains over the same 16 symbols, with different transitions.
- **addition**: `abc+def=` followed by the sum, least-significant digit first.
- **reverse**: a string of letters, then the same letters reversed.
- **sort**: a string of digits, then the digits sorted.
- **dyck**: a two-bracket Dyck language with depth at most 4.
- **facts**: `@key=value|` drawn from a fixed table of 4,096 random 3-letter keys and 3-digit values. This is pure memorisation, where parameter count rather than compute is the bottleneck.

For every token the generator also returns the entropy of its true conditional distribution. The average of these is the **loss floor** (0.9957 nats/token on the evaluation set): no model can go below it. Every result is reported as **excess loss**, the model's loss minus the floor, so 0 means the model has learned everything there is to learn.

**Setup.** GPT-style decoder: 4 layers, d = 192, 6 heads. Dense baseline FFN: 512 hidden units, 1.78 M parameters. Every MoE has about 10 M parameters in total and about 1.8 M active per token (2.97 M in the top-2 upcycling runs). 200,000 training sequences; 4,000 steps at batch 64; AdamW at 1.5 × 10⁻³ with a cosine schedule; bf16. Evaluation uses 2,048 held-out sequences. One RTX 4050 laptop GPU; the whole benchmark takes 73 minutes.

![Benchmark](docs/benchmark.png)

## What the numbers mean first: everything happens in the facts domain

| Domain | Excess loss, every model (nats/token) |
|---|---|
| markov-A, markov-B, reverse, sort, dyck | −0.004 to 0.004 |
| addition | ≤ 0.005, except two runs stopped after 2,000 steps or still learning it (0.16–0.19) |
| **facts** | **0.15 to 0.74** |

Every model, dense or MoE, learns the six algorithmic domains to within sampling noise of the floor. (Small negative values are sampling noise of the evaluation set: the floor is itself an average over 2,048 sequences.) **All differences between models below come from how many of the 4,096 facts they memorised in 4,000 steps.** A useful second view of this is *fact-digit accuracy*: the share of value digits predicted correctly. It is derived from the accuracy on deterministic facts tokens; about 0.15 means no facts memorised, 1.0 means all of them.

## 1. Dense vs MoE, and expert granularity

| Model | Total / active params | Excess loss | Facts excess | Fact-digit accuracy | ms / step | MI(domain; expert), layers 1–4 (bits) |
|---|---|---|---|---|---|---|
| dense, FFN 512 | 1.78 M / 1.78 M | 0.101 | 0.625 | 0.31 | 40 | |
| dense, FFN 4096 (8× wider) | 10.04 M / 10.04 M | 0.109 | 0.682 | 0.23 | 69 | |
| **MoE 8 × 512, top-1** | 10.04 M / 1.79 M | **0.037** | **0.227** | **0.77** | 53 | 0.17, 0.22, 0.33, 0.60 |
| MoE 16 × 256, top-2 | 10.05 M / 1.79 M | 0.078 | 0.487 | 0.48 | 55 | 1.09, 0.67, 1.24, 1.01 |
| MoE 32 × 128, top-4 | 10.06 M / 1.80 M | 0.108 | 0.673 | 0.26 | 63 | 1.43, 1.05, 1.69, 1.73 |
| MoE 64 × 64, top-8 | 10.09 M / 1.83 M | 0.086 | 0.533 | 0.42 | 78 | 1.83, 1.56, 1.95, 1.94 |
| MoE 1 shared + 32 × 128, top-3 | 10.36 M / 1.80 M | 0.114 | 0.708 | 0.20 | 50 | 1.13, 0.82, 1.04, 1.41 |

- **The best MoE beats the dense model of equal compute by a wide margin**: 0.037 vs 0.101 excess loss, at 33% more time per step. It recalls about 77% of fact digits; the dense model recalls 31%.
- **The 8× wider dense model, with the same total parameters as the MoE, is not better than the small one** (0.109 vs 0.101). Panel (a) shows why: memorising facts starts late and suddenly. Most runs sit on a plateau and then fall off it, and the dense runs only start falling in the last 500 steps. At this budget, the wide model's extra capacity is not used yet. So the result says MoE models *start memorising sooner*, not that they can hold more than a dense model of equal size.
- **Finer experts do not help here, and they cost time.** Between top-1 and top-8 the result does not move in one direction (0.037, 0.078, 0.108, 0.086). Time per step grows from 53 to 78 ms, because more, smaller matmuls run less efficiently. The shared expert did not help either.
- **Finer routing specialises more by domain.** The mutual information between a token's domain and its top-1 expert rises from 0.2–0.6 bits (8 experts) to about 1.9 bits (64 experts), out of at most 2.81. Panel (e) shows that even the 8-expert model splits work by domain in its last layer (for example 45% of addition tokens go to one expert). Specialisation and loss are not linked here: the best model is the least specialised.

## 2. Load balancing (16 × 256, top-2, capacity factor 1.25)

| Balancing | Excess loss | Facts excess | Tokens dropped | Busiest expert / mean load |
|---|---|---|---|---|
| none | 0.118 | 0.734 | **18.4%** | 2.57 |
| **Switch auxiliary loss** | **0.025** | **0.150** | 0.0% | 1.15 |
| auxiliary loss + z-loss | 0.030 | 0.184 | 0.0% | 1.12 |
| auxiliary-loss-free bias | 0.117 | 0.728 | 1.0% | 1.35 |

- **Without balancing, the router collapses onto a few experts.** The busiest expert gets 2.6 times its fair share, so with a capacity limit 18% of tokens are dropped and skip the layer. That run memorised no facts.
- **The Switch auxiliary loss is the best run in the whole study** (0.025, 93% deterministic facts accuracy). Adding a z-loss changes little.
- **The auxiliary-loss-free bias balances the load, but did not learn as well here.** It cuts the peak load from 2.57 to 1.35 and drops 1% of tokens, yet its loss is no better than no balancing at all. One likely reason is its update rate (10⁻³ per step), which was not tuned; DeepSeek-V3 applies it at a far larger scale. This is one untuned run, not a verdict on the method.

## 3. Capacity factor (8 × 512, top-1)

| Capacity factor | 0.5 | 1.0 | 1.25 | 2.0 | unlimited |
|---|---|---|---|---|---|
| Tokens dropped (eval) | 50.0% | 2.4% | 0.0% | 0.0% | 0.0% |
| Excess loss | 0.121 | 0.110 | 0.066 | 0.087 | 0.064 |

Dropping half the tokens is costly. At factor 1.0, only 2.4% of tokens are dropped but the loss is still clearly worse. From 1.25 upwards nothing is dropped, and the differences are within the run-to-run noise described below.

## 4. Routing, and a test every router should pass: is the model still causal?

A decoder must not let a token see the future. Attention masks enforce this, but **a capacity-limited router can break it**: whether a token fits under an expert's capacity depends on every other token in the batch, *including later ones*. `causality_test` replaces every token after position 64 with random tokens and measures how much the predictions at positions ≤ 64 change. A causal model gives exactly zero.

| Router | Excess loss | Earlier positions whose prediction changed | Max change in log-prob |
|---|---|---|---|
| dense FFN | | 0% | 0.0 |
| **token choice, top-2, no capacity limit** | 0.044 | **0%** | **0.0** |
| token choice, top-1, capacity 1.25 | 0.037 | 6.6% | 8.9 |
| token choice, top-2, capacity 1.25, aux loss | 0.025 | 21.6% | 14.5 |
| token choice, top-2, no balancing | 0.118 | 44.8% | 17.4 |
| **expert choice**, k = 2 | 0.114 | **99.7%** | 3.9 |

- **Every capacity-limited router in this study leaks information from the future**, even when the dropped-token rate on average is 0%: the capacity is counted over the whole batch, so the future decides whether a past token is dropped. During training this lets the model "see" later tokens in a way it cannot at generation time. A large serving system usually routes in small decoding batches where this is invisible, but the training loss is then measured under conditions generation never sees.
- **Expert choice is the extreme case.** Each expert chooses its tokens from the whole sequence, so almost every prediction depends on the future (99.7%). It is perfectly balanced by construction, but it cannot be used for autoregressive generation as is, and its loss here is no better than dense.
- **Only token choice without a capacity limit is exactly causal**, and it is also one of the best runs (0.044). It is the router to use when the per-expert load can vary.

## 5. Sparse upcycling of a half-trained dense model

| Run (4,000 steps in total) | Excess loss | Addition excess | Facts excess |
|---|---|---|---|
| dense, stopped after 2,000 steps | 0.147 | 0.193 | 0.740 |
| dense, continued to 4,000 | 0.118 | 0.000 | 0.737 |
| **upcycled to MoE 8 × 512, top-2 at step 2,000** | 0.118 | 0.000 | 0.735 |
| MoE 8 × 512, top-2 from scratch | 0.142 | 0.165 | 0.733 |

Upcycling keeps everything the dense model had learned, with no loss spike when the router is added (panel f), and it beats an MoE trained from scratch for the same number of steps: the from-scratch MoE has not yet learned addition. But in the remaining 2,000 steps the upcycled model did no better than simply continuing the dense model. None of these four runs memorised facts. A longer continuation, where the extra expert parameters can matter, would be the real test.

## Honest caveats

- **Runs of one config vary a lot, because memorising facts sets in suddenly.** The benchmark contains repeated configurations that act as a noise measurement. *MoE 8 × 512 top-1 at capacity 1.25* appears in sections 1 and 3 with excess losses of **0.037 and 0.066**. *16 × 256 top-2 with the aux loss* appears in sections 1 and 2 with **0.078 and 0.025**. These repeats run the same code with the same seed; non-deterministic GPU kernels alone make their training paths diverge. Differences smaller than about 0.05 nats are therefore not meaningful. What does hold up across all 22 runs: the dense models never memorised much (facts excess > 0.6), well-balanced top-1 and top-2 MoE runs usually did (0.15–0.49), and every run that dropped many tokens or was badly balanced did not.
- **One training budget (4,000 steps).** With longer training the dense models would also memorise the facts, and the wide dense model would very likely overtake the small one. The comparison is between models given the same short budget.
- **Small scale.** 10 M parameters and seven synthetic domains. Production MoEs specialise by token type and syntax as much as by domain, and run expert-parallel across devices; that side (all-to-all communication) is not modelled here.
- **The extra-seed stage (`--only seeds`) exists but was not run for this README.** It repeats the key rows with two more seeds.

## Usage

```bash
pip install -e ".[dev]"
pytest -q                                          # 13 tests, under a minute on CPU
moelab benchmark --quick                           # smoke run, 60 steps
moelab benchmark --out docs                        # the run behind this README (~75 min on a laptop GPU)
moelab benchmark --out docs --only balance         # re-run one stage; merged into results.json
```

```python
from moelab.model import GPT, Config
cfg = Config(ffn="moe", n_experts=16, top_k=2, d_expert=256, capacity_factor=None, balance="aux")
model = GPT(cfg)
logits, aux = model(tokens)        # aux holds the balancing loss; per-layer stats in model.moe_layers()
```

## Layout

```
src/moelab/
  data.py         seven synthetic domains with the exact per-token entropy
  model.py        GPT with dense or MoE FFN: token / expert choice, capacity, aux / z-loss / bias balancing, upcycling
  train.py        training loop; evaluation of excess loss per domain, expert assignment, MI, load, dropped tokens
  experiments.py  the benchmark stages and the causality test
  cli.py          `moelab benchmark` and the figure
tests/test_moelab.py
```

## References

- Shazeer et al. *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*, ICLR 2017.
- Lepikhin et al. *GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding*, ICLR 2021.
- Fedus, Zoph, Shazeer. *Switch Transformers*, JMLR 2022.
- Zoph et al. *ST-MoE: Designing Stable and Transferable Sparse Expert Models* (router z-loss), 2022.
- Zhou et al. *Mixture-of-Experts with Expert Choice Routing*, NeurIPS 2022.
- Dai et al. *DeepSeekMoE: Towards Ultimate Expert Specialization*, 2024.
- DeepSeek-AI. *DeepSeek-V3 Technical Report* (auxiliary-loss-free balancing), 2024.
- Komatsuzaki et al. *Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints*, ICLR 2023.
