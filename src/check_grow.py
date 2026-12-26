"""Caches that grow with the conversation (GPU): the same logits and the same saved state to the bit as with large caches from the start; also when memory is short or a step of moving them
fails, and nothing may be lost then; shrinking must give the memory back."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gpu; from tokenizers import Tokenizer
t0 = time.time(); e = gpu.GpuEngine("models/i4cw", 60000, verbose=False); L, real = e.L, gpu.available; q = Tokenizer.from_file("models/src/tokenizer.json").encode(open("/usr/lib/python3.12/argparse.py").read()).ids; bad = 0; P = 4600; size = {}; hit = {}
class Lib:                                                                   # counts memory, and fails on request: hit = {name: calls until then}
    def __getattr__(s, k):
        f = getattr(L, k)
        def call(*a):
            if k in hit:
                hit[k] -= 1
                if hit[k] == 0: del hit[k]; return None if k == "g_alloc" else -1
            r = f(*a)
            if k == "g_alloc": size[r] = a[0]
            if k == "g_free": size.pop(a[0], None)
            return r
        return call if k in ("g_alloc", "g_free", "g_copy", "g_setarg") else f
e.L = Lib(); caps = lambda: sorted({x[2] for x in e.kv if x[3]}); mb = lambda: sum(size.values()) / 1e6
def say(name, ok): global bad; bad += not ok; print(f"{time.time()-t0:5.1f} s  {name:100} {'ok' if ok else 'WRONG'}   (room for {e.cap})", flush=True)
def small(c=1024): e.reset(); [e.move(v, c) for v, x in enumerate(e.kv) if x[3]]; e.cap = c
def go(p, sizes):
    k = 0
    while e.n < p: n = min(sizes[k % len(sizes)], p - e.n); k += 1; y = e.forward(q[e.n:e.n + n], raw=True).copy()
    return y
def tail(): e.mark(); y = [e.check(q[9000:9008]).copy()]; e.commit(8); y += [e.forward([t], raw=True).copy() for t in q[9008:9011]]; e.rewind(P); return y
same = lambda a, b: len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))
def file(b=b""): f = os.fdopen(os.memfd_create("state"), "w+b"); f.write(b); f.flush(); f.seek(0); return f      # numpy wants a real file
def state(): e.mark(); f = file(); e.save(f, P); f.flush(); f.seek(0); return f.read()
def tries(f):
    try: f(); return True
    except gpu.NoRoom: return False
e.fit(20000); y0 = go(P, [256, 100, 1, 256]); s0 = state(); ref = tail(); small(); say("grown while reading, in other pieces: last logits, saved state, 11 more tokens", np.array_equal(go(P, [256, 256, 13, 256]), y0) and state() == s0 and same(tail(), ref) and e.cap >= P)
gpu.available = lambda: 2 << 30; a = tries(lambda: e.fit(30000)); gpu.available = real; say("too little memory: reported, and the conversation goes on", not a and same(tail(), ref))
c0, m0, n0 = e.cap, mb(), len(size)
for f, k in (("g_alloc", 1), ("g_alloc", 2), ("g_alloc", 7), ("g_copy", 1), ("g_copy", 11), ("g_copy", 40), ("g_setarg", 1), ("g_setarg", 3), ("g_setarg", 60)):
    small(c0) if len(caps()) > 1 or e.cap != c0 else None; e.restore(file(s0), P); n0 = len(size); hit[f] = k; a = tries(lambda: e.fit(c0 + 5000)); fired = f not in hit; hit.clear(); ok = fired and not a and len(size) == n0 and e.cap == c0 and same(tail(), ref); say(f"{f} fails at call {k}: reported, nothing lost, conversation goes on; sizes {caps()}", ok)
e.fit(c0 + 5000); say("then it grows after all", len(caps()) == 1 and e.cap >= c0 + 5000 and same(tail(), ref))
if real() > gpu.RESERVE + (1 << 30):
    e.fit(50000); c1 = e.cap; gpu.available = lambda: 5 << 30; e.restore(file(s0), P, 50000); say(f"loading a state for a conversation of 50,000 keeps the room ({c1} -> {e.cap})", e.cap == c1 and same(tail(), ref))
    time.sleep(.3); a0 = real(); e.fit(P + 1); gpu.available = real; time.sleep(.3); back = (real() - a0) / 1e6; want = (c1 - e.cap) * gpu.KVB / 1e6 * 8; say(f"shrunk while memory is short ({c1} -> {e.cap}): {back:.0f} MB given back, {want:.0f} expected", e.cap < c1 and back > want - 200 and same(tail(), ref))
else: print("not enough memory for the last two tests")
print("all ok" if not bad else f"{bad} WRONG"); sys.exit(bad > 0)
