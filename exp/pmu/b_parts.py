# mean time per visit of every kernel between the start of `up` and the end of `down`, versions in turns. args: versions,.. tokens [position]
vs, T = args[0].split(","), int(args[1]); p = int(args[2]) if len(args) > 2 else 1500; L = base.L; q = (ids * 41)[p:p + T]; E = [load(v) for v in vs]; A = [{} for _ in vs]; names = ("up", "up1", "ex1", "exn", "exrest", "act", "actw", "down", "down1"); tot = [[] for _ in vs]
for e in E: e.reset(); e.prefill((ids * 40)[:p])
R = max(4, 14 // T + 3)
for r in range(R + 1):
    for k in (range(len(vs)) if r % 2 else reversed(range(len(vs)))):
        e = E[k]; e.prof = 1; e.run(q); e.prof = 0; sp = L.g_spans(); st = 0; s = 0
        for c in range(e.first, e.end):
            if not sp[2 * c] or not r: continue
            n = L.g_name(c).decode()
            if n in names: A[k][n] = A[k].get(n, 0) + (sp[2 * c + 1] - sp[2 * c]) / 48e3 / R
            if n in ("up", "up1", "ex1", "exn"): st = sp[2 * c]
            if n in ("down", "down1", "exrest") or n in ("ex1", "exn") and not any(L.g_name(x) in (b"down", b"exrest") and sp[2 * x] for x in range(c + 1, c + 4)): s += (sp[2 * c + 1] - st) / 48e3
        if r: tot[k].append(s)
for k, v in enumerate(vs): print(f"T={T} {v:8s} experts {np.median(tot[k]):.0f} us a visit: " + ", ".join(f"{n} {x:.0f}" for n, x in A[k].items()), flush=True)
