"""GPU engine: going back, and saving and loading, must continue with the same logits to the bit as a run that never did. Also long contexts (argument: tokens)."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, tempfile, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from gpu import GpuEngine; from tokenizers import Tokenizer
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000; e = GpuEngine("models/i4cw", N + 512, win=4096); T = Tokenizer.from_file("models/src/tokenizer.json"); rng = np.random.default_rng(0)
ids = T.encode("".join(open(f).read() for f in ("ref/modeling_inkling2_loop.py", "README.md", "src/graphs.py", "src/runtime.py"))).ids; ids = (ids * (N // len(ids) + 1))[:N]; tail = ids[100:140]; junk = rng.integers(0, 200000, 900).tolist()
def follow():                                                        # 40 more tokens, their logits
    out = []
    for i in range(0, 40, 8): out.append(e.check(tail[i:i + 8]).copy()); e.commit(8)
    return np.concatenate(out)
def guess(): return [t for t, _ in e.draft.guess(tail[-1], lambda i, v: (int(i[0]), None), lambda c: False)[0]]
p = N - 1200; cuts = (p, N - 300); t = time.time()
e.prefill(ids[:p]); e.mark(); dt = time.time() - t; print(f"{p} tokens read at {p / dt:.0f} tok/s"); A = follow(); ga = guess(); bad = 0
def same(name): 
    global bad; y = follow(); g = guess(); ok = np.array_equal(y, A); bad += not ok; print(f"{name:52} {'identical' if ok else 'DIFFERENT, by up to %.3f' % np.abs(y.astype(np.float32) - A).max()}, draft guesses the same: {sum(a == b for a, b in zip(g, ga))} of {len(ga)}", flush=True)
assert e.reach(p) == p; e.rewind(p); same("back 40 tokens to a mark")
q = e.reach(p + 20); assert q == p + 20, q; e.rewind(q); e.rewind(p); same("back 20 tokens without a mark, then 20 more")
e.prefill(junk); assert e.reach(p + 5) == p, e.reach(p + 5); e.rewind(p); same("back 940 tokens to a mark, after other text")
with tempfile.TemporaryFile(dir="cache") as f:
    e.rewind(p); e.prefill(junk[:300]); t = time.time(); e.save(f, p); a = time.time() - t; size = f.tell(); e.reset(); e.prefill(junk); f.seek(0); t = time.time(); e.restore(f, p); print(f"saved {size / 1e6:.0f} MB in {a:.1f}s, loaded in {time.time() - t:.1f}s"); same("saved, other text read, loaded")
    assert e.reach(p - 1) == 0; e.reset(); f.seek(0); e.restore(f, p); e.prefill(junk[:100]); e.rewind(p); same("loaded, more text, back to the loaded position")
e.reset(); k = 0
while k < p: n = min(int(rng.integers(1, 65)), p - k); e.prefill(ids[k:k + n]); k += n
same("read again in random batches"); print("all identical" if not bad else f"{bad} DIFFERENT"); sys.exit(bad > 0)
