import sys, numpy as np; sys.path.insert(0, "src"); from chat import Chat
s = int(sys.argv[1]); c = Chat.__new__(Chat); c.temp, c.top_p, c.rng = .7, .95, np.random.default_rng(100 + s); r = np.random.default_rng(200 + s); v = np.sort(r.normal(0, 2, 40))[::-1]; p = np.exp(v); p /= p.sum(); ids = r.permutation(1000)[:40]; d = (ids[:25], p[:25] / p[:25].sum()); q = np.exp(v + r.normal(0, .5, 40)); q /= q.sum(); n = 500000; got = np.zeros(1000)
for g in c.rng.choice(ids, p=q, size=n): x = c.judge(d, int(g), (ids, q)); got[g if x is None else x] += 1
f = got[d[0]] / n; print(f"seed {s}: chi-square {((f - d[1]) ** 2 / d[1]).sum() * n:.0f} (24 expected, 95% below 36)")
