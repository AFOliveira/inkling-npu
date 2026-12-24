# do the weights land on 2 MB pages, and what does it bring? args: GB of memory to have compacted before loading (0: as before)
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"; import sys, time, ctypes; sys.path[:0] = ["src", "exp"]; import numpy as np
mem = lambda k: int(next(l for l in open("/proc/meminfo") if l.startswith(k)).split()[1]) / 1048576; h0 = mem("ShmemHuge"); a0 = mem("MemAvailable"); gb = float(sys.argv[1]); t = time.time()
if gb:
    lib = ctypes.CDLL(None); lib.mmap.restype = ctypes.c_void_p; lib.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]; lib.madvise.argtypes = lib.munmap.argtypes = None; n = int(gb * 1024) << 20; p = lib.mmap(None, n, 3, 0x22, -1, 0); lib.madvise(ctypes.c_void_p(p), ctypes.c_size_t(n), 14)
    (ctypes.c_char * n).from_address(p); step = 1 << 21; [ctypes.memset(p + o, 1, 1) for o in range(0, n, step)]; got = mem("AnonHuge"); lib.munmap(ctypes.c_void_p(p), ctypes.c_size_t(n)); print(f"compacting {gb} GB: {time.time()-t:.1f} s, on 2 MB pages at that moment: {got:.1f} GB")
from gpu import open_engine; t = time.time(); e = open_engine("models/i4cw", verbose=False); e.warm(); print(f"loading {time.time()-t:.1f} s; {mem('ShmemHuge')-h0:.1f} GB of the engine's {a0-mem('MemAvailable'):.1f} GB on 2 MB pages")
z = np.load("cache/trace.npz"); ids = (z["ids"].tolist() * 2)[:400]; pc = time.perf_counter; R = {}
for p in (100, 1500):
    for T, k in ((1, 24), (4, 10), (8, 8), (256, 3)):
        w = []
        for i in range(k): e.reset(); e.n = p; t = pc(); e.run(ids[:T]); w.append(pc() - t)
        R[p, T] = np.median(w[1:]) * 1e3
print("  ".join(f"T={T} at {p}: {v:.1f}" for (p, T), v in R.items()), " ms")
