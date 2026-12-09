"""A mixture of seven synthetic "domains" whose per-token conditional entropy is known exactly.

Every sequence is a stream from one domain (no domain tag: the model has to infer it from content). The
generator returns, for every target token, the entropy in nats of the true conditional distribution given the
domain and the full past. Averaged over tokens this is the loss floor: no model can beat it, and the excess
over it measures what the model has not learned yet.

Domains (shared 48-token vocabulary, chosen so that domains overlap in tokens and the router must use context):
    0 markov-A   order-1 Markov chain over 16 symbols, each with 3 random successors
    1 markov-B   a second chain over the same 16 symbols, different transitions
    2 addition   "abc+def=" followed by the 4-digit sum written least-significant digit first, then "|"
    3 reverse    ">" then 3-8 random letters, ":" then the same letters reversed, then ";"
    4 sort       "#" then 3-8 random digits, ":" then the digits sorted, then ";"
    5 dyck       a two-bracket Dyck stream with maximum depth 4
    6 facts      "@" + a 3-letter key + "=" + its 3-digit value + "|", from a fixed random table of 4,096 facts:
                 pure memorisation, the domain where parameter count (not compute) is the bottleneck
"""
from __future__ import annotations

import math

import numpy as np

DIG = list(range(0, 10))                # digits 0-9
LET = list(range(10, 26))               # 16 letters, shared by the Markov chains and the reverse task
PLUS, EQ, BAR, GT, COLON, SEMI, HASH = 26, 27, 28, 29, 30, 31, 32
AT = 37
OPEN = (33, 34)
CLOSE = (35, 36)
VOCAB = 48
DOMAINS = ["markov-A", "markov-B", "addition", "reverse", "sort", "dyck", "facts"]
N_KEY = 3
LN2 = math.log(2)


def _bern_entropy(p):
    return 0.0 if p <= 0 or p >= 1 else -(p * math.log(p) + (1 - p) * math.log(1 - p))


def markov_tables(seed=1234):
    rng = np.random.default_rng(seed)
    tabs = []
    for _ in range(2):
        P = np.zeros((16, 16))
        for i in range(16):
            nxt = rng.choice(16, 3, replace=False)
            P[i, nxt] = rng.dirichlet(np.ones(3) * 2.0)
        tabs.append(P)
    return tabs


class Generator:
    def __init__(self, seed=0, table_seed=1234):
        self.rng = np.random.default_rng(seed)
        self.tabs = markov_tables(table_seed)
        self.row_H = [np.array([-(p[p > 0] * np.log(p[p > 0])).sum() for p in P]) for P in self.tabs]
        self.cum = [np.cumsum(P, 1) for P in self.tabs]
        self.facts = np.random.default_rng(table_seed + 1).integers(0, 10, (16 ** N_KEY, 3))

    # every generator appends tokens and the entropy of each token given the past (within the domain)
    def _markov(self, k, n, toks, H):
        r = self.rng
        s = int(r.integers(16))
        toks.append(LET[s]); H.append(math.log(16))
        while len(toks) < n:
            s2 = int(np.searchsorted(self.cum[k][s], r.random()))
            toks.append(LET[min(s2, 15)]); H.append(self.row_H[k][s])
            s = min(s2, 15)

    def _addition(self, n, toks, H):
        r = self.rng
        while len(toks) < n:
            a, b = r.integers(0, 1000, 2)
            for d in f"{a:03d}":
                toks.append(int(d)); H.append(math.log(10))
            toks.append(PLUS); H.append(0.0)
            for d in f"{b:03d}":
                toks.append(int(d)); H.append(math.log(10))
            toks.append(EQ); H.append(0.0)
            for d in f"{a + b:04d}"[::-1]:
                toks.append(int(d)); H.append(0.0)
            toks.append(BAR); H.append(0.0)

    def _listy(self, n, toks, H, start, alphabet, transform):
        r = self.rng
        while len(toks) < n:
            toks.append(start); H.append(0.0)
            L = int(r.integers(3, 9))
            items = [alphabet[int(i)] for i in r.integers(0, len(alphabet), L)]
            for i, t in enumerate(items):
                # entropy of "another item (uniform) or stop": P(L = i | L >= i) for L uniform on 3..8
                h = 0.0 if i < 3 else 1.0 / (9 - i)
                toks.append(t); H.append(_bern_entropy(h) + (1 - h) * math.log(len(alphabet)))
            h = 1.0 / (9 - L)          # same distribution as at any position >= 3; it just came out "stop"
            toks.append(COLON); H.append(_bern_entropy(h) + (1 - h) * math.log(len(alphabet)))
            for t in transform(items):
                toks.append(t); H.append(0.0)
            toks.append(SEMI); H.append(0.0)

    def _dyck(self, n, toks, H):
        r = self.rng
        stack = []
        while len(toks) < n:
            d = len(stack)
            if d == 0:
                t = int(r.integers(2)); stack.append(t)
                toks.append(OPEN[t]); H.append(LN2)
            elif d == 4:
                toks.append(CLOSE[stack.pop()]); H.append(0.0)
            else:
                u = r.random()
                if u < 0.5:
                    toks.append(CLOSE[stack.pop()])
                else:
                    t = int(u >= 0.75); stack.append(t); toks.append(OPEN[t])
                H.append(1.5 * LN2)

    def _facts(self, n, toks, H):
        r = self.rng
        while len(toks) < n:
            toks.append(AT); H.append(0.0)
            key = r.integers(0, 16, N_KEY)
            for k in key:
                toks.append(LET[int(k)]); H.append(math.log(16))
            toks.append(EQ); H.append(0.0)
            idx = int(sum(int(k) * 16 ** i for i, k in enumerate(key)))
            for v in self.facts[idx]:
                toks.append(int(v)); H.append(0.0)
            toks.append(BAR); H.append(0.0)

    def sequence(self, domain, n):
        """n + 1 tokens and the entropy of tokens 1..n given everything before them (domain known)."""
        toks, H = [], []
        if domain in (0, 1):
            self._markov(domain, n + 1, toks, H)
        elif domain == 2:
            self._addition(n + 1, toks, H)
        elif domain == 3:
            self._listy(n + 1, toks, H, GT, LET, lambda s: s[::-1])
        elif domain == 4:
            self._listy(n + 1, toks, H, HASH, DIG, sorted)
        elif domain == 5:
            self._dyck(n + 1, toks, H)
        else:
            self._facts(n + 1, toks, H)
        return np.array(toks[:n + 1], np.int64), np.array(H[1:n + 1], np.float32)

    def batch(self, n_seq, seq_len, domains=None):
        doms = self.rng.integers(0, len(DOMAINS), n_seq) if domains is None else np.asarray(domains)
        X = np.empty((n_seq, seq_len + 1), np.int64)
        H = np.empty((n_seq, seq_len), np.float32)
        for i, d in enumerate(doms):
            X[i], H[i] = self.sequence(int(d), seq_len)
        return X, H, doms


def make_dataset(n_seq, seq_len=128, seed=0):
    g = Generator(seed)
    return g.batch(n_seq, seq_len)
