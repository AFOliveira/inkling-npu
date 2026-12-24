# the draft model on the GPU against the one on the NPU, fed with the same states: final states, best guesses, and the time of each part
import os, sys, time; os.environ["OPENBLAS_NUM_THREADS"] = "1"; sys.path[:0] = ["src", "exp"]; import numpy as np; from gpu import GpuEngine; from runtime import Draft; from tokenizers import Tokenizer
e = GpuEngine("models/i4cw", 4096, verbose=False); g = e.draft; e.output = lambda x, n=8, f=e.output: f(x, n); n = Draft(e, "models/i4cw/draft.npz"); q = Tokenizer.from_file("models/src/tokenizer.json").encode(open("cache/long.txt").read()[:14000]).ids; pc = time.perf_counter; rng = np.random.default_rng(0); T = {}; err = []; same = tot = 0; right = [0, 0]
def step(toks, k):
    e.check(toks); n.add(e.feat[:k], e.n); e.commit(k)
for t in range(0, 1536, 64): e.run(q[t:t + 64]); n.add(e.feat, e.n); e.commit(64)
pos = 1536; first = lambda a, v: (int(a[0]), None)
while pos < 2200:
    ga, _ = g.guess(q[pos], first, lambda c: False); hg = e.XH[:8].astype(np.float32) * 16; t = pc(); hn, w = n.block(q[pos]); w(); T.setdefault("npu block", []).append(pc() - t); na, _ = n.guess(q[pos], first, lambda c: False)
    err.append(np.abs(hg - hn).max() / np.abs(hn).max()); a, b = [t for t, _ in ga], [t for t, _ in na]; same += sum(x == y for x, y in zip(a, b)); tot += 7; real = q[pos + 1:pos + 8]
    for i, x in enumerate((a, b)): right[i] += next((j for j in range(7) if x[j] != real[j]), 7)
    k = int(rng.integers(1, 9)); step(q[pos:pos + 8], k); pos += k                       # some tokens are dropped every time
e.prof = 1; e.times()
for _ in range(20): t = pc(); e.ok(e.L.g_run(g.first, g.last, 8, 1)); T.setdefault("gpu block alone", []).append(pc() - t)
x = e.times(); e.prof = 0
for _ in range(40): t = pc(); g.block(q[pos])[1](); T.setdefault("gpu block + output layer", []).append(pc() - t)
print(f"{len(err)} drafts: largest difference of a state {max(err):.3f} (median {np.median(err):.4f}) of the largest value, same guesses {same}/{tot}; guesses right in a row: GPU {right[0]/len(err):.2f}, NPU {right[1]/len(err):.2f}")
print({k: round(np.median(v) * 1e3, 2) for k, v in T.items()}, "ms; per block:", {k: round(v / 20, 3) for k, v in x.items() if v}, flush=True); os._exit(0)
