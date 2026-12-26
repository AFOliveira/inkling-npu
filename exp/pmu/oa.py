"""The GPU's own counters, per kernel. Used inside the bench (exp/pmu/lab.py): o = OA(); o.record(set, run, spans) runs `run()` some times and splits every counter over the kernels that ran."""
import ctypes as C, threading, time, numpy as np
NS = 1e3 / 19.2                                                                  # one tick of the report clock
class OA:
    def __init__(s, node=b"/dev/dri/card1", exponent=8):
        s.L = C.CDLL("exp/pmu/out/oa3.so"); s.L.oa_read.restype = s.L.oa_values.restype = s.L.oa_lost.restype = C.c_long; s.x = exponent; r = s.L.oa_init(node)
        if r: raise OSError(f"counters: {r}")
    def open(s, name):
        r = s.L.oa_open(name.encode(), s.x)
        if r: raise OSError(f"set {name}: {r}" + (" (no permission: sysctl dev.i915.perf_stream_paranoid=0)" if r == -13 else ""))
        b = C.create_string_buffer(1 << 16); s.L.oa_counters(b, len(b)); s.k = [x.split("|") for x in b.value.decode().splitlines()] + [[f"raw{i}", "", "3", "11", "1"] for i in range(38)]
    def __enter__(s):
        """empty the driver's buffer (16 MB, 0.8 s at 13 us) while something long runs"""
        s.on = True; s.th = threading.Thread(target=s.drain, daemon=True); s.th.start(); return s
    def drain(s):
        while s.on: s.L.oa_read(); time.sleep(.05)
    def __exit__(s, *a): s.on = False; s.th.join()
    def values(s):
        """time of every interval's end and its length in ns, and per counter an amount that can be added up (percentages become ns)"""
        n = s.L.oa_read(); m = max(n, 0) // 256 + 16; t, d = np.zeros((2, m), np.uint64); s.why = np.zeros(m, np.uint32); v = np.zeros((m, len(s.k))); p = lambda a: a.ctypes.data_as(C.c_void_p); g = s.L.oa_values(p(t), p(d), p(s.why), p(v), C.c_long(m)); t, d, v = t[:g] * NS, d[:g] * NS, v[:g]; s.why = s.why[:g]
        for j, k in enumerate(s.k):
            if k[3] == "7": v[:, j] *= d / 100                                   # percent of the time
        return t, d, v
def split(t, d, v, K, off):
    """K: (start, end, name) of the kernels in ns; the amount of every counter per ns while a kernel runs alone, by least squares over all intervals"""
    names = sorted({k[2] for k in K}); ix = {n: i for i, n in enumerate(names)}; a, b = np.array([k[0] for k in K]) + off, np.array([k[1] for k in K]) + off; w = np.array([ix[k[2]] for k in K]); o = np.argsort(a); a, b, w = a[o], b[o], w[o]
    s = t - d; keep = (t > a[0]) & (s < b.max()); s, e, v = s[keep], t[keep], v[keep]; A = np.zeros((len(s), len(names) + 1)); i = np.searchsorted(e, a, "right")
    for k in range(len(a)):
        j = i[k]
        while j < len(s) and s[j] < b[k]: A[j, w[k]] += min(e[j], b[k]) - max(s[j], a[k]); j += 1
    A[:, -1] = np.maximum(0, (e - s) - A[:, :-1].sum(1)); return names + ["(nothing)"], A, v
