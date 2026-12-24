# how much accuracy does INT4 cost in each attention matrix? args: configurations "parts/group", parts of q g r k v o
import ctypes, json; from concurrent.futures import ThreadPoolExecutor
fq = ctypes.CDLL("exp/pmu/out/libfq.so").fq; fq.restype = ctypes.c_double; fq.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_long, ctypes.c_int, ctypes.c_void_p]; H = 2304; idx = json.load(open("models/i4cw/rest.json")); raw = np.memmap("models/i4cw/rest.bin", np.int8, "r")
e = load("fq"); ex = np.load("cache/exact_logits.npy", mmap_mode="r"); N = 250; lse = lambda x: x - np.logaddexp.reduce(x); cap = lambda x: np.tanh(x / 30) * 30
if "P250" not in made: P = [lse(np.asarray(ex[i], np.float64)) for i in range(N)]
for cfg in args:
    parts, gr = cfg.split("/"); t0 = pc(); errs = []
    for l in range(24):
        at = 0; o = np.empty(8576 * H + H * 3072, np.int8)
        for n, r in (("q", 3072), ("g", 3072), ("r", 384), ("k", 1024), ("v", 1024), ("o", H)):
            c = 3072 if n == "o" else H; w = raw[idx[f"{l}.W{n}"][0]:][:r * c]
            if n in parts: w = np.ascontiguousarray(w); errs.append(fq(w.ctypes.data, r, c, int(gr), o[at * H:].ctypes.data))
            else: o[at * H:at * H + r * c] = w
            at += r
        e.ok(L.g_copy(e.AW[l], o.ctypes.data, o.nbytes)) if "L" in globals() else e.ok(base.L.g_copy(e.AW[l], o.ctypes.data, o.nbytes))
    e.reset(); K, A, S = [], [], []
    for i in range(0, N, 8):
        y = np.array(e.check(ids[i:i + 8])); e.commit(len(y))
        for j in range(min(len(y), N - i)): q, p = lse(cap(y[j].astype(np.float64))), P[i + j]; K.append((np.exp(p) * (p - q)).sum()); A.append(q.argmax() == p.argmax()); S.append(-q[ids[i + j + 1]] if i + j + 1 < N else 0)
    print(f"INT4 for {parts:6s} groups of {gr:4s}: weight error {np.mean(errs)*100 if errs else 0:.3f}%  KL mean {np.mean(K):.5f} median {np.median(K):.5f} max {max(K):.3f}  same top {np.mean(A)*100:.1f}%  NLL {np.mean(S[:-1]):.4f}  ({pc()-t0:.0f} s)")
