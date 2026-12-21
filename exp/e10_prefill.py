import sys; sys.path[:0] = ["src", "exp"]
exec(open("exp/e5_kv.py").read().split('def kv(P')[0].replace("range(80)", "range(24)").replace("ts[15:]", "ts[6:]")); import graphs as Q
bench("decode experts", Q.experts(1))
for M in (8, 16, 24, 32): bench(f"prefill experts M={M}", Q.experts(M, False))
for T in (32, 64, 128, 256): bench(f"prefill attention T={T} slide", Q.attn_core(T, 1023, False))
