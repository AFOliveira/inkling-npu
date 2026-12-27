# reads a text in batches of 256, then again and again in random batches, and compares the caches of all layer visits. Says where the first difference is. args: folder of the version, tokens 2048, rounds 6, largest batch 64
import os, sys, time; os.environ["OPENBLAS_NUM_THREADS"] = "1"; V, P, R, M = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); sys.path.insert(0, V); import numpy as np, gpu; from tokenizers import Tokenizer
P = P // 16 * 16; e = gpu.GpuEngine("models/i4cw", max(4096, P + 16), draft=False, verbose=False, win=max(4096, P)); K = gpu.KVB; q = Tokenizer.from_file("models/src/tokenizer.json").encode(open("/usr/lib/python3.12/argparse.py").read()).ids; q = (q * (P // len(q) + 1))[:P]; n = P // 16; pc = time.perf_counter
def caches():
    out = np.empty((len(e.kv), 2, 8, n, K), np.uint8)
    for v, (A, B, cap, full) in enumerate(e.kv):
        for j, x in enumerate((A, B)):
            for h in range(8): e.copy(out[v, j, h].ctypes.data, x + h * (cap // 16) * K, n * K)
    return out
def read(sizes): e.reset(); y = None; [None for a, b in sizes if (e.forward(q[a:b], False), 0)[1]]; return caches()
A = read([(a, min(a + 256, P)) for a in range(0, P, 256)]); bad = 0; print(f"{V}: {P} tokens, {len(e.kv)} layer visits", flush=True)
for r in range(R):
    rng = np.random.default_rng(r); c = [0]
    while c[-1] < P: c.append(min(P, c[-1] + int(rng.integers(1, M + 1))))
    s = list(zip(c, c[1:])); t = pc(); B = read(s); d = (A != B).any((1, 2, 4))
    if not d.any(): print(f"round {r}: the same ({pc() - t:.1f}s)", flush=True); continue
    bad += 1; b = int(np.flatnonzero(d.any(0))[0]); v = int(np.flatnonzero(d[:, b])[0]); print(f"round {r}: DIFFERENT, first in positions {b * 16}-{b * 16 + 15}, first layer visit {v}; blocks that differ {int(d.any(0).sum())} of {n}; batches there {[(x, y - x) for x, y in s if y > b * 16 and x < b * 16 + 16]}", flush=True)
print(f"{bad} of {R} different"); sys.exit(bad > 0)
