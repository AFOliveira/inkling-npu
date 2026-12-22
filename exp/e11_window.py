import sys; sys.path[:0] = ["src", "exp"]
exec(open("exp/e5_kv.py").read().split('def kv(P')[0].replace("range(80)", "range(50)")); import graphs as Q
for P in (127, 255, 511, 1023): bench(f"attention T=1 window {P}", Q.attn_core(1, P, False))
for T in (2, 4, 6, 8): bench(f"attention T={T} window 1023", Q.attn_core(T, 1023, False))
for T in (4, 8): bench(f"attention T={T} window 255", Q.attn_core(T, 255, False))
