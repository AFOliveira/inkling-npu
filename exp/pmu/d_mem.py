# memory shared with the CPU: time to get, zero, copy and give back a cache of 128k tokens for one layer visit (138 MB); does the driver return freed memory, and is new memory zero?
import ctypes; L = base.L; mem = lambda: int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) / 1024; N = 131072 // 16 * 8 * 2112
def view(p, n=N): return np.ctypeslib.as_array((ctypes.c_uint8 * n).from_address(p))
m0 = mem(); t = pc(); P = [L.g_alloc(N, 1) for _ in range(4)]; t1 = pc(); m1 = mem(); nz = [int(np.count_nonzero(view(p)[::4097])) for p in P]
t2 = pc(); [ctypes.memset(p, 0, N) for p in P]; t3 = pc(); m2 = mem(); print(f"4 x {N/1e6:.0f} MB: allocate {1e3*(t1-t):.0f} ms, first zeroing {1e3*(t3-t2):.0f} ms, available {m0:.0f} -> {m1:.0f} -> {m2:.0f} MB; new memory not zero in {nz} places")
[ctypes.memset(p, 0x7f, N) for p in P]; t = pc(); L.g_copy(P[1], P[0], N); a = pc() - t; t = pc(); L.g_copy(P[3], P[2], N); print(f"GPU copy {N/1e9/a:.0f} and {N/1e9/(pc()-t):.0f} GB/s"); t = pc(); ctypes.memmove(P[1], P[0], N); print(f"CPU copy {N/1e9/(pc()-t):.0f} GB/s")
t = pc(); [L.g_free(p) for p in P]; print(f"free {1e3*(pc()-t):.0f} ms, available {mem():.0f} MB (before everything {m0:.0f})"); time.sleep(.5); print(f"half a second later {mem():.0f}")
P = [L.g_alloc(N, 1) for _ in range(4)]; print("same size again: not zero in", [int(np.count_nonzero(view(p)[::4097])) for p in P], "of", N // 4097); [L.g_free(p) for p in P]
P = [L.g_alloc(1 << 20, 1) for _ in range(4)]; [ctypes.memset(p, 0x7f, 1 << 20) for p in P]; [L.g_free(p) for p in P]; P = [L.g_alloc(1 << 20, 1) for _ in range(4)]; print("1 MB blocks: not zero in", [int(np.count_nonzero(view(p, 1 << 20)[::4097])) for p in P]); [L.g_free(p) for p in P]
