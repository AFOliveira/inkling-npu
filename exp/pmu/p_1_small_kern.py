# time per kernel of versions in random order after a real text, ms per step with errors. args: versions,.. (at most 3, the first is the reference) tokens,.. [position 1500] [seconds 40] [least ms 0.2]
import sys; rng = np.random.default_rng(); vs = args[0].split(","); Ts = list(map(int, args[1].split(","))); p = int(args[2]) if len(args) > 2 else 1500; S = float(args[3]) if len(args) > 3 else 40; least = float(args[4]) if len(args) > 4 else .2
real = sum(json.load(open("exp/pmu/held_out.json"))["ids"], []); L = base.L; E = [load(v) for v in vs]; q = real[p:p + 256]; same = {"rows4m": "rows4", "attnf": "attnF", "attn_sum": "attnF", "upm": "up", "downm": "down", "gate_down4": "gate_down", "gate_up4": "gate_up", "routerm": "router", "rows16m": "rows16"}
for e in E:
    if hasattr(e, "fit"): e.fit(p + 257)
    if getattr(e, "read", 0) != p:
        e.reset()
        for i in range(0, p, 256): n = min(p, i + 256) - i; e.run(real[i:i + n]); e.commit(n)
        e.read = p
def step(e, T):
    """busy ms per kernel name: overlaps count once, for the one that began first; gaps where nothing runs count as (nothing)"""
    e.reset(); e.n = p; e.prof = 1; e.run(q[:T]); e.prof = 0; sp = L.g_spans(); k = sorted((int(sp[2 * c]), int(sp[2 * c + 1]), L.g_name(c).decode()) for c in range(e.first, e.end) if sp[2 * c]); end = k[0][0]; D = {"(nothing)": 0.}
    for a, b, n in k:
        n = n.split("_")[0] if n.startswith(("rows4_", "out4", "attnf")) else n; n = same.get(n, n)
        if a > end: D["(nothing)"] += (a - end) / 1e6
        if b > end: D[n] = D.get(n, 0) + (b - max(a, end)) / 1e6; end = b
    D["= step"] = (end - k[0][0]) / 1e6; big = ("up", "down", "rows4", "out4", "experts1", "experts2", "experts4", "experts8"); D["= mine"] = sum(v for n, v in D.items() if n not in big and not n.startswith("=")); return D
for T in Ts:
    W = [[] for _ in vs]; t1 = pc() + S / len(Ts); r = 0
    while r < 4 or pc() < t1:
        for k in rng.permutation(len(vs)):
            D = step(E[k], T)
            if r: W[k].append(D)
        r += 1
    n = r - 1; names = sorted({k for w in W for D in w for k in D}, key=lambda k: -max(np.median([D.get(k, 0) for D in w]) for w in W)); print(f"T={T} at {p}, {n} rounds, {rd('/sys/class/drm/card1/gt_act_freq_mhz')} MHz {temp()}C: " + ", ".join(vs))
    for k in names:
        X = np.array([[D.get(k, 0) for D in w] for w in W]); m = np.median(X, 1)
        if m.max() < least: continue
        err = lambda d: 1.25 * (np.percentile(d, 75) - np.percentile(d, 25)) / 1.35 / n ** .5; print(f"   {k:11s} {m[0]:8.2f}" + "".join(f"   {m[j]:8.2f} ({np.median(X[j] - X[0]):+7.2f} ±{err(X[j] - X[0]):.2f})" for j in range(1, len(vs))), flush=True)
