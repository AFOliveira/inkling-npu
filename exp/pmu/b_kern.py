# per kernel: mean time from its start to its end (not shared out), ms per step, versions in turns; and the time from the first small kernel after the experts to the end of rows4. args: versions,.. tokens
vs, T = args[0].split(","), int(args[1]); p = 1500; L = base.L; q = (ids * 41)[p:p + T]; E = [load(v) for v in vs]; A = [{} for _ in vs]; W = [[] for _ in vs]; O = [[] for _ in vs]
for e in E: e.reset(); e.prefill((ids * 40)[:p])
R = 10
for r in range(R + 1):
    for k in (range(len(vs)) if r % 2 else reversed(range(len(vs)))):
        e = E[k]; e.prof = 1; e.run(q); e.prof = 0; sp = L.g_spans(); a = b = 0; m = None; qk = None
        for c in range(e.first, e.end):
            if not sp[2 * c] or not r: continue
            n = L.g_name(c).decode().rstrip("0123456789").rstrip("_"); A[k][n] = A[k].get(n, 0) + (sp[2 * c + 1] - sp[2 * c]) / 1e6 / R
            if n == "merge": m = sp[2 * c]
            if n == "rows" and m: last = sp[2 * c + 1]
            if n == "qkv": a += (sp[2 * c] - m) / 1e6 if m else 0; qk = sp[2 * c]
            if n == "route": b += (sp[2 * c] - qk) / 1e6
        if r: W[k].append(a); O[k].append(b)
for k, v in enumerate(vs): print(f"T={T} {v}: merge to end of rows4 {np.median(W[k]):.2f} ms, qkv to end of out4 {np.median(O[k]):.2f} ms   " + " ".join(f"{n} {x:.2f}" for n, x in sorted(A[k].items(), key=lambda t: -t[1]) if x > .3), flush=True)
