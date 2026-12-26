# time of single kernels in versions run in random order after a real text. args: versions,.. (at most 3, the first is the reference) tokens,.. [position 1500] [seconds 40] [kernels,.. upm,act,downm,plan_many]
rng = np.random.default_rng(); L = base.L; vs = args[0].split(","); Ts = list(map(int, args[1].split(","))); p = int(args[2]) if len(args) > 2 else 1500; S = float(args[3]) if len(args) > 3 else 40; ks = args[4].split(",") if len(args) > 4 else ["upm", "act", "downm", "plan_many"]
real = sum(json.load(open("exp/pmu/held_out.json"))["ids"], []); E = [load(v) for v in vs]
for e in E:
    if hasattr(e, "fit"): e.fit(p + 257)
    if getattr(e, "read", 0) != p:
        e.reset()
        for i in range(0, p, 256): n = min(p, i + 256) - i; e.run(real[i:i + n]); e.commit(n)
        e.read = p
q = real[p:p + 256]
def one(e, T):
    e.reset(); e.n = p; e.prof = 1; e.run(q[:T]); e.prof = 0; sp = L.g_spans(); c = [c for c in range(e.first, e.end) if sp[2 * c]]; r = {k: 0. for k in ks}
    for i in c:
        n = L.g_name(i).decode()
        for k in ks:
            if n == k: r[k] += (sp[2 * i + 1] - sp[2 * i]) / 1e6
    return [r[k] for k in ks] + [(max(sp[2 * i + 1] for i in c) - min(sp[2 * i] for i in c)) / 1e6]
for T in Ts:
    W = [[] for _ in vs]; t1 = pc() + S / len(Ts); r = 0
    while r < 5 or pc() < t1:
        for k in rng.permutation(len(vs)):
            x = one(E[k], T)
            if r: W[k].append(x)
        r += 1
    W = np.array(W); n = r - 1; print(f"T={T} at {p}, {n} rounds, {rd('/sys/class/drm/card1/gt_act_freq_mhz')} MHz {temp()}C")
    for j, k in enumerate(ks + ["step"]):
        X = W[:, :, j] / np.maximum(W[0, :, j], 1e-9); print(f"   {k:10s} " + "   ".join(f"{v} {np.median(w):.2f} ms" + ("" if i == 0 else f" ({(np.median(x)-1)*100:+.1f}% ±{1.25*(np.percentile(x, 75)-np.percentile(x, 25))/1.35/n**.5*100:.1f})") for i, (v, w, x) in enumerate(zip(vs, W[:, :, j], X))), flush=True)
