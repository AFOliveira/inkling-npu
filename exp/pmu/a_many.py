# versions in turns: whole step (without profiling) and us per visit from the start of each kernel to the start of the next one, loop visits / others. args: versions,.. tokens [position] [rounds]
try:
    import ctypes
    if len(args) > 4: F = ctypes.CDLL("exp/pmu/out/liba_flush.so"); F.fl_mask.argtypes = [ctypes.c_uint64]; assert F.fl_on() == 0; F.fl_mask(sum(1 << int(i) for i in args[4].split(",")))
    def go(e, q):
        if len(args) > 4: F.fl_zero(); h = e.start(q); F.fl_send(); e.finish(h, len(q))
        else: e.run(q)
    vs, T = args[0].split(","), int(args[1]); p = int(args[2]) if len(args) > 2 else 1500; R = int(args[3]) if len(args) > 3 else 6; L = base.L; q = (ids * 41)[p:p + T]; E = [load(v) for v in vs]; W = [[] for _ in vs]; A = [{} for _ in vs]
    for e in E:
        e.reset(); e.prefill((ids * 40)[:p])
    for r in range(R * 5):
        for k in (range(len(vs)) if r % 2 else reversed(range(len(vs)))): t = pc(); go(E[k], q); W[k].append(pc() - t)
    for r in range(R + 1):
        for k in (range(len(vs)) if r % 2 else reversed(range(len(vs)))):
            e = E[k]; e.prof = 1; go(e, q); e.prof = 0; sp = L.g_spans()
            if not r: continue
            for vi in range(48):
                lo = 18 <= vi < 42; ks = sorted((sp[2 * c], sp[2 * c + 1], L.g_name(c).decode()) for c in range(*e.vis[vi]) if sp[2 * c]); ks = [x for x in ks if x[2] not in ("fetch", "rows16")]
                nx = next((sp[2 * c] for c in range(e.vis[vi][1], e.end) if sp[2 * c]), 0)
                for i, (a, b, n) in enumerate(ks):
                    n = n.rstrip("0123456789").rstrip("_"); to = ks[i + 1][0] if i + 1 < len(ks) else nx or b; d = A[k].setdefault(n, [0, 0]); d[not lo] += (to - a) / 24e3 / R
    w0 = np.array(W[0])
    for k, v in enumerate(vs):
        w = np.array(W[k]); x = w / w0; print(f"{v}: {np.median(w)*1e3:.2f} ms ({(np.median(x)-1)*100:+.1f}% ±{1.25*np.std(x)/len(x)**.5*100:.1f}); us per visit, loop/other: " + "  ".join(f"{n} {a:.0f}/{b:.0f}" for n, (a, b) in A[k].items()) + f"  sum {sum(a for a, b in A[k].values()):.0f}/{sum(b for a, b in A[k].values()):.0f}", flush=True)
finally:
    if len(args) > 4: assert F.fl_off() == 0
