# replays recorded answers under different guessing policies, with measured times (ms): model by batch size, draft, chain link
import json, numpy as np, itertools, sys
R = json.load(open("exp/pmu/out/guesses.json")); MS = np.array([49.6, 63.7, 75.7, 81.7, 94.8, 102.8, 111.9, 119.0]); STEP = 1.2; DR, LINK = 9.8, .27; C = MS / MS[0]
OLD = (0, .5, .75, .85, .93, .97, 1.), (.03, .25, .36, .55, .70, .90, .98)
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
def play(rec, cal, new, k=dict(rate=.2, cap=32, start=.3, trust=.0, floor=.2, decay=1.)):
    """time and tokens of one answer. new: pause logic by running gain with trust; else the present one"""
    i = 0; t = 0.; gain = k["start"]; wait = pause = 0; b = 0.; n_tok = len(rec); drafts = 0
    while i < n_tok:
        cf, r = rec[i]; left = n_tok - i; tried = wait == 0; wait = max(0, wait - 1); n = 1; td = 0.
        if tried:
            drafts += 1; P = []
            for c in cf:
                p = float(np.interp(c, *cal)); p = 1 / (1 + np.exp(-(lg(p) + b))) if k["trust"] else p; P.append((P[-1] if P else 1) * p)
                if P[-1] < k["floor"]: break
            td = (DR + LINK * len(P)) / MS[0]; best = -1; acc = 0.
            for m in range(1, min(len(P) + 1, left) + 1):
                v = (1 + sum(P[:m - 1])) / (C[m - 1] + td * k.get("sunk", 1))
                if v > best: best, n = v, m
        got = min(r, n - 1) + 1 if n > 1 else 1; got = min(got, left); t += MS[n - 1] + STEP + td * MS[0]
        if tried:
            if k["trust"]:                                                  # move the odds by how the first guesses (sent or not) turned out
                for j in range(min(len(P), r + 1)):
                    q = P[j] / (P[j - 1] if j else 1); b += k["trust"] * ((1. if r > j else 0.) - q)
                b = float(np.clip(b, -3, 1.5))
            won = got - C[n - 1] - td; gain += k["rate"] * (won - gain)
            pause = 0 if gain > 0 or won > 1 else min(k["cap"], 2 * pause or 2); wait = pause
        i += got
    return t, n_tok, drafts
def score(cal, k, keys=None): o = {a: play(R[a], cal, 0, k) for a in (keys or R)}; return o, np.mean([n / t * 1e3 for t, n, _ in o.values()])
if __name__ == "__main__":
    base = dict(rate=.2, cap=32, start=.3, trust=0., floor=.2)
    # calibration from the data
    X = [(c, r > j) for v in R.values() for cf, r in v for j, c in enumerate(cf) if r >= j]; c, y = np.array(X, float).T; edges = [0, .3, .5, .65, .8, .9, .95, .98, .995, 1.001]; pts = [(c[(c >= a) & (c < b)].mean(), y[(c >= a) & (c < b)].mean(), ((c >= a) & (c < b)).sum()) for a, b in zip(edges, edges[1:])]; print("confidence -> right:", " ".join(f"{a:.2f}:{b:.2f}({n})" for a, b, n in pts))
    NEW = (0., *[round(float(a), 3) for a, _, _ in pts], 1.), (.02, *[round(float(b), 3) for _, b, _ in pts], .99)
    show = lambda name, o, m: print(f"{name:34s} {m:5.2f} tok/s  " + " ".join(f"{a} {n/t*1e3:.1f}" for a, (t, n, _) in o.items()))
    show("no guessing", {a: (len(v) * (MS[0] + STEP), len(v), 0) for a, v in R.items()}, 1e3 / (MS[0] + STEP)); show("now", *score(OLD, base)); show("fitted calibration", *score(NEW, base))
    keys = list(R); A, B = keys[::2], keys[1::2]; res = []
    for rate, cap, start, trust, floor in itertools.product((.05, .1, .2), (4, 8, 16, 32), (0., .3, .6), (0., .1, .2, .4), (.1, .2, .3)):
        k = dict(rate=rate, cap=cap, start=start, trust=trust, floor=floor); res.append((score(NEW, k, A)[1], score(NEW, k, B)[1], k))
    for tune, test, i in (("even", "odd", 0), ("odd", "even", 1)): b = max(res, key=lambda r: r[i]); print(f"best on the {tune} answers {b[i]:.2f}, on the {test} ones {b[1-i]:.2f} (now {score(OLD, base, (B, A)[i])[1]:.2f}):", b[2])
    b = max(res, key=lambda r: r[0] + r[1]); show("best on all " + str(tuple(b[2].values())), *score(NEW, b[2])); top = sorted(res, key=lambda r: -r[0] - r[1])[:8]; [print(f"  {r[0]:.2f} {r[1]:.2f}", r[2]) for r in top]; print("fitted", NEW)
    lim = {a: (lambda v: None)(v) for a, v in R.items()}
