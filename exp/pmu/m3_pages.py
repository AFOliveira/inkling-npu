# read speed of 64 MB buffers that got 2 MB pages against those that did not
import re; L = base.L; H = 2304; huge = lambda: int(re.search(r"ShmemHugePages:\s+(\d+)", open("/proc/meminfo").read()).group(1)) / 1024; o = b"-cl-std=CL3.0 -cl-mad-enable -cl-no-signed-zeros -DMT=64 -DRR=128 -DFLOOR=8192"
src = open("src/gpu.cl").read() + r'''
SG kernel void rd(global const uchar *W0, global float *Y, int step) { uint8 a = 0; global const uchar *p = W0 + (long)get_group_id(0) * 16384; for (int i = 0; i < 32; i++) a ^= intel_sub_group_block_read8((global const uint *)(p + i * 512)); a.lo ^= a.hi; if ((a.s0 ^ a.s1 ^ a.s2 ^ a.s3) == 12345) Y[0] = 1; }
'''; e = load("src"); e.ok(L.g_program(src.encode(), o, b"exp/pmu/out/m3.bin")); Y = L.g_alloc(4096, 0)
def add(name, args, gx, gy, lx): args = [x if isinstance(x, tuple) else ("p", x) for x in args]; v = np.array([x[1] for x in args], np.uint64); return e.ok(L.g_add(name.encode(), "".join(x[0] for x in args).encode(), v.ctypes.data, gx, gy, lx, 1, 0, 1, 64))
def speed(p, n, k=15):
    c = add("rd", (p, Y, ("i", 0)), n // 16384 * 16, 1, 16); t = []
    for _ in range(k): a = pc(); L.g_run(c, c + 1, 1, 0); t.append(pc() - a)
    return n / (np.median(t) - 60e-6) / 1e9
n = 64 << 20; got = []
for i in range(24):
    h = huge(); p = L.g_alloc(n, 0)
    if not p: break
    got.append((p, huge() - h))
[speed(p, n, 3) for p, _ in got[:4]]; r = [(h, speed(p, n)) for p, h in got]; r2 = [(h, speed(p, n)) for p, h in got[::-1]]
print("64 MB buffers, MB in large pages -> GB/s:", " ".join(f"{h:.0f}->{(v + w) / 2:.0f}" for (h, v), (_, w) in zip(r, r2[::-1])))
a = [(v + w) / 2 for (h, v), (_, w) in zip(r, r2[::-1]) if h > 48]; b = [(v + w) / 2 for (h, v), (_, w) in zip(r, r2[::-1]) if h < 16]; print(f"mostly large pages: {np.mean(a) if a else 0:.1f} GB/s ({len(a)}), mostly small: {np.mean(b) if b else 0:.1f} GB/s ({len(b)})")
W = [(l, speed(base.EW[l], 510 << 20, 5)) for l in range(0, 24, 3)]; print("expert weights, whole layer:", " ".join(f"{l}:{v:.0f}" for l, v in W), "GB/s;  output layer", f"{speed(base.WU, 440 << 20, 5):.0f}")
[L.g_free(p) for p, _ in got]; L.g_free(Y)
