# one step as a timeline: how long each kernel keeps the GPU busy (overlaps counted once, for the one that started first), how long nothing runs, and the floor given by the weights read. args: version tokens,.. positions,.. [rounds]
v, bs, ps = args[0], list(map(int, args[1].split(","))), list(map(int, args[2].split(","))); R = int(args[3]) if len(args) > 3 else 12; L = base.L; q = (ids * 3)[:256]; e = load(v)
def valid(e):
    r = np.random.default_rng(0)
    for K, V, cap, full in e.kv:
        for X, sc in ((K, .05), (V, .024)):
            b = r.integers(-127, 128, (64, 2112), np.int8); b[:, 2048:] = np.full((64, 16), sc, np.float32).view(np.int8); b = np.tile(b, (8 * (cap // 16) // 64 + 1, 1))[:8 * (cap // 16)]; L.g_copy(X, b.ctypes.data, b.nbytes)
if not getattr(e, "filled", 0): valid(e); e.filled = 1
for T in bs:
    for p in ps:
        B, G, N, tot = {}, {}, {}, []
        for r in range(R + 1):
            e.reset(); e.n = p; e.prof = 1; e.run(q[:T]); e.prof = 0; sp = L.g_spans(); k = sorted((sp[2 * c], sp[2 * c + 1], L.g_name(c).decode()) for c in range(e.first, e.end) if sp[2 * c])
            if not r: continue
            end = k[0][0]; tot.append((max(x[1] for x in k) - k[0][0]) / 1e6)
            for a, b, n in k:
                n = n.rstrip("0123456789").rstrip("_"); N[n] = N.get(n, 0) + 1 / R
                if a > end: G[n] = G.get(n, 0) + (a - end) / 1e6 / R
                if b > end: B[n] = B.get(n, 0) + (b - max(a, end)) / 1e6 / R; end = b
        print(f"T={T} at {p}: {np.median(tot):.2f} ms; busy {sum(B.values()):.2f}, nothing running {sum(G.values()):.2f} in {sum(N.values()):.0f} kernels  {rd('/sys/class/drm/card1/gt_act_freq_mhz')} MHz")
        print("   " + "  ".join(f"{n} {B.get(n, 0):.2f}+{G.get(n, 0):.2f} ({N[n]:.0f})" for n in sorted(N, key=lambda n: -B.get(n, 0) - G.get(n, 0))), flush=True)
