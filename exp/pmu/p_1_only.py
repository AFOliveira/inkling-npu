# time of some kernels alone: only their commands run, visit after visit, versions in random order; far less noise than whole steps. args: versions,.. kernels,.. tokens,.. [seconds 40]
# (inputs are those of a real batch; a version uses those of the kernels it has; the time from the first one's start to the last one's end counts)
rng = np.random.default_rng(); vs = args[0].split(","); names = args[1].split(","); Ts = list(map(int, args[2].split(","))); S = float(args[3]) if len(args) > 3 else 40; p = 1500; real = sum(json.load(open("exp/pmu/held_out.json"))["ids"], []); L = base.L; E = [load(v) for v in vs]
for e in E:
    if hasattr(e, "fit"): e.fit(p + 257)
    if getattr(e, "read", 0) != p:
        e.reset()
        for i in range(0, p, 256): n = min(p, i + 256) - i; e.run(real[i:i + n]); e.commit(n)
        e.read = p
f0 = rd("/sys/class/drm/card1/gt_act_freq_mhz")
for T in Ts:
    W = []; q = real[p:p + T]; R = [[] for _ in vs]; Z = [{} for _ in vs]; t1 = pc() + S / len(Ts); r = 0
    for e in E:
        e.reset(); e.n = p; e.prof = 1; e.run(q); e.prof = 0; sp = L.g_spans(); w = []
        for a, b in e.vis:
            i = [c for c in range(a, b) if sp[2 * c] and L.g_name(c).decode().rstrip("0123456789").rstrip("_") in names or sp[2 * c] and L.g_name(c).decode() in names]
            if i: w.append((min(i), max(i) + 1))
        W.append(w)
    while r < 3 or pc() < t1:
        for k in rng.permutation(len(vs)):
            e = E[k]; e.reset(); e.n = p; e.run(q, upto=0); t = 0
            for a, b in W[k]:
                L.g_run(a, b, T, 1); sp = L.g_spans(); s = [int(sp[2 * c]) for c in range(a, b) if sp[2 * c]]; t += max(int(sp[2 * c + 1]) for c in range(a, b) if sp[2 * c]) - min(s)
                for c in range(a, b):
                    if sp[2 * c]: n = L.g_name(c).decode(); Z[k].setdefault(n, {}).setdefault(r, []).append(int(sp[2 * c + 1] - sp[2 * c]) / 1e6)
            R[k].append(t / 1e6)
        r += 1
    R = np.array(R)[:, 1:]; g = lambda x: 1.25 * np.std(x) / len(x) ** .5
    print(f"T={T}, {len(W[0])} visits, {R.shape[1]} rounds, {f0} MHz {temp()}C: " + "   ".join(f"{v} {np.median(x):.2f} ms" + (f" ({100 * (np.median(x / R[0]) - 1):+.1f}% ±{100 * g(x / R[0]):.1f})" if i else f" ±{g(x):.2f}") + (" [" + " ".join(f"{n} {np.median([sum(y) for y in z.values()]):.2f}" for n, z in Z[i].items()) + "]" if len(Z[i]) > 1 else "") for i, (v, x) in enumerate(zip(vs, R))), flush=True)
