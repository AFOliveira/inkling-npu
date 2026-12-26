# does the driver ever give freed shared memory back? growing sizes, freed one after the other
import ctypes; L = base.L; mem = lambda: int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) / 1024; m0 = mem()
for r in range(2):
    top = 0
    for k in range(1, 25): n = (r * 24 + k) * 12 << 20; p = L.g_alloc(n, 1); ctypes.memset(p, 1, n); top = max(top, m0 - mem()); L.g_free(p)
    print(f"sizes up to {n >> 20} MB, one at a time, {sum((r * 24 + k) * 12 for k in range(1, 25))} MB in all: held right after {m0 - mem():.0f} MB, at most {top:.0f}", flush=True); t = pc()
    for w in (2, 5, 5, 5): time.sleep(w); print(f"  after {pc()-t:.0f} s: {m0 - mem():.0f} MB held", flush=True)
