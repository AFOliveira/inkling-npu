# where two versions first differ: the rows' results Y and the attention output's rows AY after one layer visit. args: versions a,b tokens visits,.. [position]
vs = args[0].split(","); T = int(args[1]); V = list(map(int, args[2].split(","))); p = int(args[3]) if len(args) > 3 else 1500; real = sum(json.load(open("exp/pmu/held_out.json"))["ids"], []); L = base.L; E = [load(v) for v in vs]
for e in E:
    if hasattr(e, "fit"): e.fit(p + 257)
    if getattr(e, "read", 0) != p:
        e.reset()
        for i in range(0, p, 256): n = min(p, i + 256) - i; e.run(real[i:i + n]); e.commit(n)
        e.read = p
def get(e, a, sh): b = np.empty(sh, np.float32); L.g_copy(b.ctypes.data, a, b.nbytes); return b
for v in V:
    R = []
    for e in E: e.reset(); e.n = p; e.run(real[p:p + T], upto=v); R.append([get(e, e.spare[1], (T, 8576)), get(e, e.spare[2], (T, 2304))])
    for n, k in (("Y", 0), ("AY", 1)):
        a, b = R[0][k], R[1][k]; d = a != b; t, r = np.nonzero(d); print(f"visit {v} {n}: {d.sum()} of {d.size} differ, largest {np.abs(a - b).max():.3g} (values up to {np.abs(a).max():.3g})" + (f"; tokens {np.unique(t)[:20]} rows {np.unique(r)[:20]}.. {len(np.unique(r))}; first {a[d][:4]} {b[d][:4]}" if d.any() else ""), flush=True)
