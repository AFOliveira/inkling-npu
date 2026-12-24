# how close the kernels that read weights are to the memory's limit: GB of weights they need and GB/s they get. args: version, batch sizes
import ctypes
e = load(args[0]); L = base.L; EXP, UPB, ATT, OUT, HEAD = 3981312, 2654208, 2144 * 4992, 576 * 6656, 50015 * 4992; P = e.plan_at; buf = (ctypes.c_int * 4)()
for T in map(int, args[1].split(",")):
    fill(e); ne = []
    for v in range(48):
        if T == 1: ne.append(8); continue
        e.run(ids[60:60 + T], upto=v); L.g_copy(ctypes.addressof(buf), P, 16); ne.append(buf[0])
    R = {}
    for _ in range(6):
        e.prof = 1; e.run(ids[60:60 + T]); e.prof = 0; sp = L.g_spans(); D = {}
        for c in range(e.first, e.end):
            a, b = sp[2 * c], sp[2 * c + 1]
            if a: n = L.g_name(c).decode(); n = {"rows": "attention in", "out4": "attention out"}.get(n[:4], n) if n != "rows16" else n; D[n] = D.get(n, 0) + (b - a) / 1e6
        for k, x in D.items(): R.setdefault(k, []).append(x)
    M = {k: float(np.median(x)) for k, x in R.items()}; N = sum(ne); u, d = [k for k in M if k in ("up", "up1", "upm")][0], [k for k in M if k in ("down", "down1", "downm")][0]; tot = 0
    print(f"T={T}: {N/48:.1f} experts a visit; all kernels {sum(v for k, v in M.items() if k != 'fetch' and k != 'rows16'):.1f} ms")
    for k, b in ((u, N * UPB), (d, N * (EXP - UPB)), ("attention in", 48 * ATT), ("attention out", 48 * OUT)): tot += b; print(f"   {k:14s} {M[k]:6.1f} ms  {b/1e9:5.2f} GB  {b/1e6/M[k]:5.1f} GB/s   at 85 GB/s: {b/85e6:5.1f} ms")
    print(f"   all weights {tot/1e9:.2f} GB: {tot/85e6:.1f} ms at 85 GB/s; other kernels: " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(M.items(), key=lambda x: -x[1]) if v > .3 and k not in (u, d, "attention in", "attention out", "fetch", "rows16")))
