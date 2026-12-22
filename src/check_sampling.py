"""Rejection sampling must reproduce the main model's distribution whatever the draft proposes (no NPU needed)."""
import os, sys, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from chat import Chat
c = Chat.__new__(Chat); c.temp, c.top_p, c.rng = .7, .95, np.random.default_rng(0); r = np.random.default_rng(1)
for name in ("similar draft", "bad draft", "disjoint draft"):
    v = np.sort(r.normal(0, 2, 40))[::-1]; p = np.exp(v); p /= p.sum(); ids = r.permutation(1000)[:40]; k = 25; d = (ids[:k], p[:k] / p[:k].sum())
    q = {"similar draft": lambda: np.exp(v + r.normal(0, .5, 40)), "bad draft": lambda: np.exp(-v), "disjoint draft": lambda: np.ones(40)}[name](); qi = ids if name != "disjoint draft" else np.arange(2000, 2040); q = q / q.sum(); n = 200000; got = {}; kept = 0
    for _ in range(n): g = int(c.rng.choice(qi, p=q)); x = c.judge(d, g, (qi, q)); kept += x is None; x = g if x is None else x; got[x] = got.get(x, 0) + 1
    f = np.array([got.get(int(i), 0) / n for i in d[0]]); chi = (((f - d[1]) ** 2 / d[1]).sum() * n); print(f"{name:15} kept {kept/n:.2f} (theory {sum(min(a, dict(zip(qi.tolist(), q)).get(int(i), 0)) for i, a in zip(*d)):.2f})  chi-square {chi:.0f} for {k-1} degrees of freedom  tokens outside the distribution {n - sum(got.get(int(i), 0) for i in d[0])}")
