# versions in turns at several context lengths (timing only: the caches are not filled). args: versions,.. batches,.. positions,.. [rounds]
vs, bs, ps = args[0].split(","), list(map(int, args[1].split(","))), list(map(int, args[2].split(","))); L = base.L; q = (ids * 3)[:256]
for T in bs:
    for p in ps:
        W, A = {v: [] for v in vs}, {v: [] for v in vs}
        for r in range(int(args[3]) if len(args) > 3 else (8 if T <= 8 else 3)):
            for v in vs[::1 if r % 2 else -1]:
                e = load(v); e.reset(); e.n = p; e.run(q[:T]); t = pc(); e.run(q[:T]); W[v].append(pc() - t); e.prof = 1; e.run(q[:T]); e.prof = 0; sp = L.g_spans(); m = sp[2 * e.end - 1]
                A[v].append(sum(sp[2 * c + 1] - sp[2 * c] for c in range(e.first, e.end) if m - 4e9 < sp[2 * c] < sp[2 * c + 1] <= m and L.g_name(c).startswith(b"attn")) / 1e6)
        print(f"T={T:3d} at {p:5d}: " + "   ".join(f"{v} {np.median(W[v])*1e3:.1f} ms (attention {np.median(A[v]):.1f})" for v in vs), flush=True)
