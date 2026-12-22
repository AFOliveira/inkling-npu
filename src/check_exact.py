"""GPU engine: any grouping of the same tokens into batches, with wrong guesses in between, must give the same logits to the bit."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from gpu import GpuEngine, MT, NV
e = GpuEngine("models/i4cw", draft=False, verbose=False); z = np.load("cache/trace.npz"); ids = z["ids"].tolist()[:int(sys.argv[1]) if len(sys.argv) > 1 else 240]; rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0); A = np.zeros((len(ids), NV), np.float16)
for i, t in enumerate(ids): A[i] = e.check([t])[0]; e.commit(1)
bad = n = 0
for name, sizes in (("batches of 8", (8, 9)), ("batches of 1 to 8", (1, 9)), ("batches of 1 to 8 with wrong guesses", None)):
    e.reset(); d = []
    while e.n < len(ids):
        k = min(int(rng.integers(*(sizes or (1, 9)))), len(ids) - e.n); junk = [] if sizes else rng.integers(0, NV, int(rng.integers(0, 9 - k))).tolist(); y = e.check(ids[e.n:e.n + k] + junk); d += [np.abs(y[j].astype(np.float32) - A[e.n + j]).max() for j in range(k)]; e.commit(k)
    print(f"{name:38} identical logits for {np.mean(np.array(d) == 0):.3f} of {len(d)} tokens, largest difference {max(d):.4f}", flush=True)
for i in range(6):
    e.reset(); cuts = [0, *sorted(rng.integers(1, len(ids) - 1, 3).tolist()), len(ids) - 1]; [e.prefill(ids[a:b]) for a, b in zip(cuts, cuts[1:]) if b > a]; bad += not np.array_equal(e.check(ids[-1:])[0], A[-1]); n += 1
print(f"prompts cut at random places (up to {MT} tokens per batch): {n - bad} of {n} identical")
