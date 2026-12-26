# versions in turns, one batch size after the other: whole step, median and its spread, relative to the first version. args: versions,.. tokens,.. [position] [rounds]
vs, bs = args[0].split(","), list(map(int, args[1].split(","))); p = int(args[2]) if len(args) > 2 else 60; R = int(args[3]) if len(args) > 3 else 40; Y = {}
E = [load(v) for v in vs]
for e in E: e.reset(); e.prefill((ids * 40)[:p])
for T in bs:
    q = (ids * 41)[p:p + T]; W = [[] for _ in vs]; r_ = max(8, R // max(1, T // 2))
    for r in range(r_ + 1):
        for k in (range(len(vs)) if r % 2 else reversed(range(len(vs)))): t = pc(); E[k].run(q); W[k].append(pc() - t)
    for k, e in enumerate(E): e.run(q); e.head(0, min(T, 8)); Y[k] = e.LG[:min(T, 8)].copy(); assert np.isfinite(Y[k]).all()
    a = np.array([w[1:] for w in W]) * 1e3; print(f"T={T} at {p}: {vs[0]} {np.median(a[0]):.2f} ms" + "".join(f"   {v} {np.median(a[k + 1]):.2f} ({(np.median(a[k + 1] / a[0]) - 1) * 100:+.1f}% ±{125 * np.std(a[k + 1] / a[0]) / r_ ** .5:.1f}{', same' if np.array_equal(Y[0], Y[k + 1]) else ', DIFFERENT'})" for k, v in enumerate(vs[1:])), f" {temp()}C", flush=True)
