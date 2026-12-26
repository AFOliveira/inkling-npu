# time of every kernel inside whole steps after a real text, versions in random order. args: versions,.. tokens,.. [position 1500] [seconds 40] [kernels at least this many ms, 1]
rng = np.random.default_rng(); vs = args[0].split(","); Ts = list(map(int, args[1].split(","))); p = int(args[2]) if len(args) > 2 else 1500; S = float(args[3]) if len(args) > 3 else 40; least = float(args[4]) if len(args) > 4 else 1.; real = sum(json.load(open("exp/pmu/held_out.json"))["ids"], []); L = base.L; E = [load(v) for v in vs]
for e in E:
    if hasattr(e, "fit"): e.fit(p + 257)
    if getattr(e, "read", 0) != p:
        e.reset()
        for i in range(0, p, 256): n = min(p, i + 256) - i; e.run(real[i:i + n]); e.commit(n)
        e.read = p
q = real[p:p + 256]; out = {}
for T in Ts:
    W = [{} for _ in vs]; tot = [[] for _ in vs]; t1 = pc() + S / len(Ts); r = 0; X = []
    while r < 4 or pc() < t1:
        for k in rng.permutation(len(vs)):
            e = E[k]; e.reset(); e.n = p; e.prof = 1; e.run(q[:T]); e.prof = 0; sp = L.g_spans(); K = sorted((int(sp[2 * c]), int(sp[2 * c + 1]), L.g_name(c).decode()) for c in range(e.first, e.end) if sp[2 * c])
            if not r: X.append((k, e.FE[:T].copy())); continue
            B, end = {"(nothing)": 0}, K[0][0]
            for a, b, n in K:
                if a > end: B["(nothing)"] += (a - end) / 1e6
                if b > end: B[n] = B.get(n, 0) + (b - max(a, end)) / 1e6; end = b
            tot[k].append((end - K[0][0]) / 1e6)
            for n, x in B.items(): W[k].setdefault(n, []).append(x)
        r += 1
    X = dict(X); same = [bool(np.array_equal(X[0], X[k])) for k in range(len(vs))]; names = sorted({n for w in W for n in w}, key=lambda n: -max(np.median(w.get(n, [0])) for w in W)); f = lambda x: f"{np.median(x):8.2f} ±{1.25 * np.std(x) / max(1, len(x)) ** .5:4.2f}" if x else " " * 14
    print(f"T={T} at {p}, {r - 1} rounds, {rd('/sys/class/drm/card1/gt_act_freq_mhz')} MHz {temp()}C\n{'ms per step':16s}" + "".join(f"{v:>16s}" for v in vs) + f"\n{'all':16s}" + "".join(f"  {f(x)}" for x in tot) + "   states identical: " + " ".join(map(str, same)))
    for n in names:
        if max(np.median(w.get(n, [0])) for w in W) >= least: print(f"{n:16s}" + "".join(f"  {f(w.get(n, []))}" for w in W))
    sys.stdout.flush()
