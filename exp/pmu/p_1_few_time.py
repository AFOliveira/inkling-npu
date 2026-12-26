# where versions differ: time per kernel (overlaps counted once, for the one that started first) and the gaps before it, in random order after a real text. args: versions,.. tokens [position 1500] [seconds 40]
rng = np.random.default_rng(); vs = args[0].split(","); T = int(args[1]); p = int(args[2]) if len(args) > 2 else 1500; S = float(args[3]) if len(args) > 3 else 40; real = sum(json.load(open("exp/pmu/held_out.json"))["ids"], []); E = [load(v) for v in vs]; q = real[p:p + 256]; L = base.L
for e in E:
    if hasattr(e, "fit"): e.fit(p + 257)
    if getattr(e, "read", 0) != p:
        e.reset()
        for i in range(0, p, 256): n = min(p, i + 256) - i; e.run(real[i:i + n]); e.commit(n)
        e.read = p
W = [[] for _ in vs]; t1 = pc() + S; r = 0; short = lambda n: n.rstrip("0123456789").rstrip("_") if n.split("_")[0] in ("out4", "rows4", "attnf") else n
while r < 5 or pc() < t1:
    for k in rng.permutation(len(vs)):
        e = E[k]; e.reset(); e.n = p; e.prof = 1; e.run(q[:T]); e.prof = 0; sp = L.g_spans(); K = sorted((int(sp[2 * c]), int(sp[2 * c + 1]), short(L.g_name(c).decode())) for c in range(e.first, e.end) if sp[2 * c]); d = {}; end = K[0][0]
        for a, b, n in K:
            if a > end: d["gap before " + n] = d.get("gap before " + n, 0) + (a - end) / 1e3
            if b > end: d[n] = d.get(n, 0) + (b - max(a, end)) / 1e3; end = max(end, b)
            if n.startswith(("experts", "upm", "downm")): d["(length of " + n + ")"] = d.get("(length of " + n + ")", 0) + (b - a) / 1e3
        d["whole step"] = (end - K[0][0]) / 1e3
        if r: W[k].append(d)
    r += 1
names = sorted({n for w in W for d in w for n in d}, key=lambda n: -np.median([d.get(n, 0) for d in W[0]])); n = r - 1; print(f"T={T} at {p}: us per step, median of {n} rounds; {rd('/sys/class/drm/card1/gt_act_freq_mhz')} MHz {temp()}C\n{'':28s}{vs[0]:>9s}" + "".join(f"{v:>22s}" for v in vs[1:]))
for m in names:
    x = np.array([[d.get(m, 0) for d in w] for w in W])
    if np.median(x) < 40: continue
    print(f"{m:28s}{np.median(x[0]):9.0f}" + "".join(f"{np.median(x[k]):9.0f} ({np.median(x[k] - x[0]):+5.0f} ±{1.25 * (np.percentile(x[k] - x[0], 75) - np.percentile(x[k] - x[0], 25)) / 1.35 / n ** .5:3.0f})" for k in range(1, len(vs))), flush=True)
