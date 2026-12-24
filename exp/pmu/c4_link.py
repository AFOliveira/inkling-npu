# the draft's chain on ~1,000 likely tokens against the full vocabulary: same guesses? and how long do the parts take?
import os, sys, time; os.environ["OPENBLAS_NUM_THREADS"] = "1"; sys.path[:0] = ["src", "exp"]; import numpy as np, runtime as R; from runtime import NV, ptr; from gpu import GpuEngine; from tokenizers import Tokenizer; import re
e = GpuEngine("models/i4cw", 1024, verbose=False); tk = Tokenizer.from_file("models/src/tokenizer.json"); src = open("exp/pmu/m17_pair.py").read(); pt, ma = [re.search(n + r' = """(.*?)"""', src, re.S).group(1) for n in ("pt", "ma")]; pc = time.perf_counter; D = e.draft; n = same = near = 0; dc = []; T = dict(npu=[], out=[], likely=[], link=[], full=[]); K = []
full = R.LIB.draft_step; full.argtypes = [R.PTR] * 6 + [R.L, R.ctypes.c_int, R.PTR, R.PTR]
orig = R.LIB.draft_likely; class_ids, class_val = np.zeros(64, np.int32), np.zeros(64, np.float32)
class Spy:
    def __getattr__(s, k): return getattr(LIB0, k)
    def draft_likely(s, b, w, sc, bi, su, lat, c, m, k, i, v):
        global n, same
        t = pc(); LIB0.draft_likely(b, w, sc, bi, su, lat, c, m, k, i, v); T["link"].append(pc() - t); t = pc(); full(b, w, sc, bi, su, lat, NV, 64, ptr(class_ids), ptr(class_val)); T["full"].append(pc() - t); a = np.ctypeslib.as_array((R.ctypes.c_int32 * 64).from_address(i)); x = np.ctypeslib.as_array((R.ctypes.c_float * 64).from_address(v)); n += 1; same += a[0] == class_ids[0]; p, q = np.exp(x - x[0]), np.exp(class_val - class_val[0]); dc.append(abs(1 / p.sum() - 1 / q.sum())); K.append(m)
    def likely(s, *a): t = pc(); LIB0.likely(*a); T["likely"].append(pc() - t)
LIB0 = R.LIB; R.LIB = Spy(); out = e.output
def timed(x): t = pc(); y = out(x); T["out"].append(pc() - t); return y
e.output = timed
for text in (open("cache/long.txt").read()[:2500], open("/usr/lib/python3.12/heapq.py").read()[5200:7600], pt, ma):
    q = tk.encode(text).ids[:400]; e.reset(); e.prefill(q[:64]); i = 64
    while i + 9 < len(q): t = pc(); D.guess(q[i], lambda a, v: (int(a[0]), None), lambda c: False); T["npu"].append(pc() - t); e.check(q[i:i + 8]); e.commit(8); i += 8
print(f"{n} links: same best token {same/n*100:.2f}%, confidence differs by {np.mean(dc):.5f} on average, {max(dc):.3f} at most; candidates {min(K)} to {max(K)}"); print({k: f"{np.median(v)*1e3:.2f} ms" for k, v in T.items()}, "(npu: the whole guess including the checks here)")
