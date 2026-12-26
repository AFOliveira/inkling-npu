"""r1's own fill() with the real driver: what do its staging buffers cost once the weights are loaded? args: folder"""
import os, sys, time; D = sys.argv[1]; sys.path.insert(0, D + "/src"); import numpy as np, gpu
class E(gpu.GpuEngine):
    def __init__(s): s.L = gpu.library(); assert s.L.g_init(b"kernel void t(global int *x) { x[get_global_id(0)] = 1; }", b"-cl-std=CL3.0", D.encode() + b"/t.bin") == 0, s.L.g_msg()
def mb():
    time.sleep(.3); return sorted(gpu.available() / 1e6 for _ in range(5) if time.sleep(.05) is None)[2]
e = E(); N = 8 * gpu.ESZ; w = np.ones(N, np.uint8); draft = np.ones(130940928, np.uint8); small = [np.ones(n, np.uint8) for n in (400000, 100000, 27648, 64)]; to = e.buf((N,), np.uint8, False); to2 = [e.buf((a.size,), np.uint8, False) for a in (draft, *small)]
a = mb(); e.fill([(w, 0, N, to)] * 48); b = mb(); first = getattr(e, "keep", None); print(f"  weights through 8 buffers of {N / 1e6:.1f} MB: afterwards {a - b:.0f} MB less than before", flush=True)
e.fill([(x, 0, x.nbytes, p) for x, p in zip((draft, *small), to2)]); c = mb(); print(f"  the draft model's weights: {b - c:.0f} MB more, together {a - c:.0f} MB; the first 8 buffers are known to nobody any more: {first is not None and getattr(e, 'keep', None) is not first}")
if first:
    for x in (*first, *e.keep): e.free(x.ctypes.data)
    d = mb(); time.sleep(12); print(f"  both sets freed by hand: {a - d:.0f} MB still gone after 0.5 s, {a - mb():.0f} MB after 13 s")
else: time.sleep(12); print(f"  12 s later: {a - mb():.0f} MB")
os._exit(0)
