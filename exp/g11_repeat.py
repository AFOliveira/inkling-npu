"""Is the GPU engine deterministic? The same batch over the same state, many times; then the whole prompt again from scratch."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, numpy as np; sys.path.insert(0, "src"); from gpu import GpuEngine
e = GpuEngine("models/i4cw", draft=False, verbose=False, opts=" ".join(sys.argv[1:])); z = np.load("cache/trace.npz"); ids = z["ids"].tolist(); ls = lambda x: (lambda y: y - np.logaddexp.reduce(y))(np.tanh(x.astype(np.float64) / 30) * 30); kl = lambda p, q: (np.exp(p) * (p - q)).sum()
def rep(name, f, k):
    Y = [f() for _ in range(k)]; m = np.median(np.stack(Y), 0); d = np.array([[kl(ls(a), ls(b)) for a, b in zip(m, y)] for y in Y]); same = np.mean([np.array_equal(y, Y[0]) for y in Y]); print(f"{name:42} bit-identical runs {same:.2f}, KL from the median run: max {d.max():.4f}, runs above 0.05: {(d.max(1) > .05).sum()} of {k}, worst positions {np.unravel_index(d.argmax(), d.shape)}", flush=True)
e.prefill(ids[:60])
for n in (1, 2, 4, 6, 8): rep(f"same batch of {n} over the same 60 tokens", lambda: e.check(ids[60:60 + n]).copy().astype(np.float32), 40 if n < 6 else 60)
def scratch(cut): e.reset(); e.prefill(ids[:cut]); e.prefill(ids[cut:120]); return e.check(ids[120:126]).copy().astype(np.float32)
rep("120 tokens from scratch, then a batch of 6", lambda: scratch(64), 12); rng = np.random.default_rng(0); rep("the same, split at random places", lambda: scratch(int(rng.integers(3, 117))), 12)
