# time from the start of `up` to the end of `down` (whatever they are called), per visit, for versions in turns. args: versions,.. tokens [position]
vs, T = args[0].split(","), int(args[1]); p = int(args[2]) if len(args) > 2 else 1500; L = base.L; q = (ids * 41)[p:p + T]; E = [load(v) for v in vs]; A = [[] for _ in vs]; ns = ("up", "up1", "ex1", "exn", "down", "down1", "act")
for e in E: e.reset(); e.prefill((ids * 40)[:p])
for r in range(13):
    for k in (range(len(vs)) if r % 2 else reversed(range(len(vs)))):
        e = E[k]; e.prof = 1; e.run(q); e.prof = 0; sp = L.g_spans(); K = sorted((sp[2 * c], sp[2 * c + 1], L.g_name(c).decode()) for c in range(e.first, e.end) if sp[2 * c]); s, prev = [], 0
        st = None; tot = 0; n = 0
        for a, b, nm in K:
            if nm in ("up", "up1", "ex1", "exn"): st = a
            if nm in ("down", "down1", "ex1", "exn"): s.append(b - st)
        if r: A[k].append((np.sum(s) / 1e6, (K[-1][1] - K[0][0]) / 1e6))
print(f"T={T} at {p}: " + "   ".join(f"{v}: experts {np.median([a[0] for a in A[k]]):.2f} ms ({np.median([a[0] for a in A[k]])/48*1e3:.0f} us a visit), step {np.median([a[1] for a in A[k]]):.2f}" for k, v in enumerate(vs)), flush=True)
