# how many different experts a batch reads, the speed that means, and what the memory gives: GPU alone, CPU alone, both
import ctypes, threading, re
e = load("pl"); L = base.L; src = open("src/gpu.py").read(); P = None
al = e.buf
# the plan buffer: found by its size among this version's buffers
cl = open(ROOT + "/src/gpu.cl").read()
q = __import__("tokenizers").Tokenizer.from_file("models/src/tokenizer.json").encode(open("cache/long.txt").read()[:9000]).ids
names = {}; e.prof = 1
for T in (1, 2, 4, 8, 64):
    e.reset(); e.prefill(q[:128]); n = []; up = dn = 0.
    for r in range(3 if T > 8 else 8):
        e.run(q[128 + r * T:128 + r * T + T]); sp = L.g_spans()
        for c in range(e.first, e.end):
            if sp[2 * c]: k = L.g_name(c).decode(); up += (sp[2*c+1] - sp[2*c]) * (k == "up"); dn += (sp[2*c+1] - sp[2*c]) * (k == "down")
        a = np.zeros(1, np.int32)
        e.commit(T)
    R = 3 if T > 8 else 8; names[T] = (up / R / 48e3, dn / R / 48e3)
e.prof = 0
# number of experts: from the choice buffers, by running visit by visit
import inspect
cnt = {}
if hasattr(e, "PL"):
    for T in (1, 2, 4, 8, 64):
        e.reset(); e.prefill(q[:128]); n = []
        for v in range(48): e.run(q[128:128 + T], v); a = np.zeros(1, np.int32); e.copy(a.ctypes.data, e.PL, 4); n.append(int(a[0]))
        cnt[T] = np.mean(n); u, d = names[T]; print(f"T={T}: {cnt[T]:.1f} experts per visit; up {u:.0f} us = {cnt[T]*2.654208e6/u/1e3:.1f} GB/s, down {d:.0f} us = {cnt[T]*1.327104e6/d/1e3:.1f} GB/s")
