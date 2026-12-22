import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, glob, numpy as np; sys.path.insert(0, "src"); from gpu import GpuEngine; from runtime import Engine
kind = sys.argv[1]; e = Engine("models/i4cw", draft=False, verbose=False) if kind == "npu" else GpuEngine("models/i4cw", draft=False, verbose=False, opts=""); z = np.load("cache/tie_case.npz"); seq, x = z["seq"].tolist(), z["x"].tolist(); rng = np.random.default_rng(3)
ls = lambda x: (lambda y: y - np.logaddexp.reduce(y))(np.tanh(x.astype(np.float64) / 30) * 30); kl = lambda p, q: (np.exp(p) * (p - q)).sum(); Y = []; ex = []
for r in range(12 if kind != "npu" else 8):
    e.reset(); cuts = [0, *sorted(rng.integers(1, len(seq), 3).tolist()), len(seq)] if r else [0, len(seq)]
    for a, b in zip(cuts, cuts[1:]):
        if b > a: e.prefill(seq[a:b])
    e.forward(x[:-6], False); Y.append(ls(e.check(x[-6:])[4]))
D = np.array([[kl(p, q) for q in Y] for p in Y]); g = [0] * len(Y); k = 0
for i in range(len(Y)):
    j = next((j for j in range(i) if D[j, i] < .08), None); g[i] = g[j] if j is not None else (k := k + 1)
print(f"{kind}: {len(Y)} replays fall into {k} group(s) {g}; largest KL between two replays {D.max():.3f}")
