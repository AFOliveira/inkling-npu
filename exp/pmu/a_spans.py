# timeline of one kind of visit, us from the visit's start. args: version T position [visits,..]
import ctypes; v, T, p = args[0], int(args[1]), int(args[2]); V = list(map(int, args[3].split(","))) if len(args) > 3 else [2, 20, 23]; L = base.L; e = load(v); q = (ids * 3)[:256]; fill(e); A = {}
for r in range(10):
    e.reset(); e.n = p; e.prof = 1; e.run(q[:T]); e.prof = 0; sp = L.g_spans()
    if r < 2: continue
    for vi in V:
        a = e.vis[vi][0]; b = e.vis[vi][1]; t0 = sp[2 * a]
        for c in range(a, b):
            if sp[2 * c]: A.setdefault((vi, c), []).append(((sp[2 * c] - t0) / 1e3, (sp[2 * c + 1] - t0) / 1e3))
for vi in V: print(f"visit {vi}: " + " ".join(f"{L.g_name(c).decode()}[{np.median([x[0] for x in y]):.0f}-{np.median([x[1] for x in y]):.0f}]" for (w, c), y in sorted(A.items()) if w == vi))
