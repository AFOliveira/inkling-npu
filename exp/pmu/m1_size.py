# time of the INT8 row kernel against the number of rows: intercept = fixed cost, slope = steady bandwidth
import ctypes; L = base.L; H = 2304; e = load("src"); fill(e)
def add(name, args, gx, gy, lx, per=1, par=0, lo=1, hi=64):
    args = [x if isinstance(x, tuple) else ("p", x) for x in args]; v = np.array([x[1] for x in args], np.uint64); return e.ok(L.g_add(name.encode(), "".join(x[0] for x in args).encode(), v.ctypes.data, gx, gy, lx, per, par, lo, hi))
Y = L.g_alloc(4 * 250000 * 8, 0); L.g_program(open("src/gpu.cl").read().encode(), b"-cl-std=CL3.0 -cl-mad-enable -cl-no-signed-zeros -DMT=64 -DRR=128 -DFLOOR=8192", b"exp/pmu/out/m1.bin"); X = e.XH.ctypes.data; U = e.U.ctypes.data; XD = L.g_alloc(4 * H * 64, 0)
for T in (1, 4, 8):
    e.U[0] = T; r = []
    for R in (512, 1024, 2048, 4096, 6144, 8192, 8576, 12288, 16384, 32768, 65536, 131072):
        k = add("rows8", (base.WU, base.US, XD, Y, U, ("i", H), ("i", 1 << 17 if T == 1 else 131072), ("i", 0)), R // 4 * 16, 1, 16, 8); t = []
        for i in range(25): a = pc(); L.g_run(k, k + 1, T, 0); t.append(pc() - a)
        r.append((R, float(np.median(t)) * 1e6))
    x = np.array(r); s1, i1 = np.polyfit(x[2:9, 0], x[2:9, 1], 1); print(f"T={T}: " + " ".join(f"{int(a)}:{b:.0f}us={a*H/b/1e3:.0f}GB/s" for a, b in r)); print(f"   fixed {i1:.0f} us (includes one submission), steady {H/s1/1e3:.0f} GB/s")
t = []
k = add("pick", (Y, base.FB[0], XD, Y, Y, U), 16, 1, 16)
for i in range(200): a = pc(); L.g_run(k, k + 1, 1, 0); t.append(pc() - a)
print(f"smallest kernel alone, submission included: {np.median(t)*1e6:.0f} us"); t2 = []
for i in range(50): a = pc(); [None for _ in ()]; L.g_run(k, k + 1, 1, 0); t2.append(pc() - a)
[L.g_free(p) for p in (Y, XD)]
