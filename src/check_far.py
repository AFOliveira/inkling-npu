"""Far into a text (GPU): the same tokens singly, in batches of several sizes and read in other pieces must give the same logits to the bit. Looks where kernels change (attention of the global
layers from 2,000, 2,200, 7,000 and 9,000 tokens on, GpuEngine.FAR) and at 8,192, from where these layers sharpen their attention."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from gpu import open_engine, GpuEngine; from tokenizers import Tokenizer
AT = sorted({8192, *(f[-1] for f in GpuEngine.FAR)}); P, N = AT[-1] - 24, 48; t0 = time.time(); q = Tokenizer.from_file("models/src/tokenizer.json").encode(open("/usr/lib/python3.12/argparse.py").read() + open("cache/long.txt").read()).ids[:P + N]; assert len(q) == P + N; e = open_engine("models/i4cw", 12288, verbose=False); bad = 0
def some(p, T):
    """logits of the N tokens after p, read in batches of T"""
    y = []
    for i in range(0, N, T):
        t = q[p + i:p + min(N, i + T)]; e.run(t)
        for k in range(0, len(t), 8): m = min(8, len(t) - k); e.head(k, m); y.append(e.LG[:m].copy())
        e.commit(len(t))
    return np.concatenate(y)
for p in AT:
    p -= 24; e.prefill(q[e.n:p]); e.mark(); ref = some(p, 1); assert np.isfinite(ref[:, :1000]).all(); wrong = []
    for T in (2, 3, 4, 8, 33, 48):
        e.rewind(p)
        if not np.array_equal(some(p, T), ref): wrong.append(T)
    e.rewind(p); bad += bool(wrong); print(f"tokens {p}..{p + N - 1}, singly and in batches of 2, 3, 4, 8, 33 and 48: {'identical' if not wrong else f'DIFFERENT in batches of {wrong}'}   {time.time() - t0:.0f} s", flush=True)
e.reset(); r = np.random.default_rng(0)
while e.n < P: k = min(P - e.n, int(r.integers(1, 257))); e.forward(q[e.n:e.n + k], False)
same = np.array_equal(some(P, N), ref); bad += not same; print(f"all {P} tokens read again in pieces of random length: {'identical' if same else 'DIFFERENT'}   {time.time() - t0:.0f} s"); sys.exit(bad > 0)
