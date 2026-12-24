"""Beyond 8,192 tokens, where the global layers sharpen their attention: the same tokens in batches of 1, 8 and 96, and read in other pieces, must give the same logits to the bit (GPU)."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from gpu import open_engine; from tokenizers import Tokenizer
P = 8190; q = Tokenizer.from_file("models/src/tokenizer.json").encode(open("/usr/lib/python3.12/argparse.py").read() + open("cache/long.txt").read()).ids[:P + 96]; assert len(q) == P + 96; e = open_engine("models/i4cw", 12288, verbose=False)
def last(T):
    y = []
    for i in range(0, 96, T):
        t = q[P + i:P + min(96, i + T)]; e.run(t)
        for k in range(0, len(t), 8): m = min(8, len(t) - k); e.head(k, m); y.append(e.LG[:m].copy())
        e.commit(len(t))
    return np.concatenate(y)
e.prefill(q[:P]); e.mark(); ref = last(1); bad = 0
for T in (8, 96): e.rewind(P); same = np.array_equal(last(T), ref); bad += not same; print(f"batches of {T}: {'identical' if same else 'DIFFERENT'}", flush=True)
e.reset(); n = 0; r = np.random.default_rng(0)
while n < P: k = min(P - n, int(r.integers(1, 257))); e.forward(q[n:n + k], False); n += k
same = np.array_equal(last(96), ref); bad += not same; print(f"read in {P // 128} or so pieces of random length: {'identical' if same else 'DIFFERENT'}"); sys.exit(bad)
