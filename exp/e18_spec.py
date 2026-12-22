import sys; sys.path[:0] = ["src", "exp"]
exec(open("exp/e5_kv.py").read().split('def kv(P')[0].replace("range(80)", "range(45)").replace("ts[15:]", "ts[12:]")); import graphs as Q
bench("(warm-up)", Q.experts(1)); bench("experts now, T=1", Q.experts(1))
for w in sys.argv[1:]:
    if w == "ex":
        for K, p in ((8, False), (8, True), (16, False), (16, True)): bench(f"experts T=8 K={K} {'one tensor' if p else 'as now'}", Q.experts_multi(8, K, p))
        for K in (8, 12, 16, 20, 24, 32): bench(f"experts T=4 K={K}", Q.experts_multi(4, K, False))
    if w == "dr":
        for P in (255, 1023): bench(f"draft i4 P={P}", Q.draft(P))
        bench("draft i8 P=1023", Q.draft(1023, wt=ov.Type.i8))
    if w == "at":
        for T in (1, 4, 8):
            for P in (255, 511, 1023): bench(f"attention T={T} window {P}", Q.attn_core(T, P, False))
