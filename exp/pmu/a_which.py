# what makes a kernel cold? code size x number of kernels x what runs in between. us above the same kernel when it runs all the time
L = base.L
SRC = "#define SG __attribute__((intel_reqd_sub_group_size(16)))\n#define A1 x = x * y + z; z = z * x + y; y = y * z + x;\n#define A8 A1 A1 A1 A1 A1 A1 A1 A1\n#define A64 A8 A8 A8 A8 A8 A8 A8 A8\n"
for n, b in (("s", "A8 A8 A8 A8"), ("m", "A64"), ("b", "A64 A64 A64")):
    for k in range(24): SRC += f"SG kernel void {n}{k}(global float *A) {{ float x = get_global_id(0) + {k}.5f, y = x * 1.0001f, z = x * .9f; {b} if (x + y == 12345.f) A[0] = z; }}\n"
SRC += "SG kernel void flush(global uint *A, global const uint *B, int n) { uint8 z = 0; int g = get_group_id(0); for (int i = 0; i < n; i++) z ^= intel_sub_group_block_read8(B + (g * n + i) * 128); if (z.s0 + z.s3 == 0x12345678) A[0] = 1; }\n"
r = L.g_program(SRC.encode(), b"-cl-std=CL3.0 -cl-mad-enable", b"exp/pmu/out/a_whi.bin"); r >= 0 or print(L.g_msg()); A = L.g_alloc(4096, 0); B = L.g_alloc(16 << 20, 0); L.g_use(r)
def add(n, kinds, *a, gx, lx): v = np.array(a, np.uint64); return L.g_add(n.encode(), kinds, v.ctypes.data, gx, 1, lx, 1, 0, 1, 64)
view = L.g_view(B, 16 << 20, 1)
for what in ("1024 threads, 16 MB through L3", "1024 threads, 16 MB past L3", "1024 threads, 1 MB in L3", "nothing"):
    for n, kb in (("s", 1.6), ("m", 2.9), ("b", 7.7)):
        T = {}
        J = {}
        for K in (1, 2, 4, 6, 8, 12, 16, 24):
            c, c0 = [], L.g_count()
            for rep in range(max(2, 24 // K) + 1):
                for k in range(K):
                    if what[0] == "1": add("flush", b"mpi" if 0 else (b"pmi" if "past" in what else b"ppi"), A, view if "past" in what else B, 2 if "1 MB" in what else 32, gx=1024 * 16, lx=16)
                    c.append(add(f"{n}{k}", b"p", A, gx=288, lx=288))
            J[K] = (c0, c[-1] + 1, c[K:])
        for _ in range(4):
            for K, (a, b, c) in J.items(): L.g_run(a, b, 1, 1); sp = L.g_spans(); T.setdefault(K, []).extend([(sp[2 * i + 1] - sp[2 * i]) / 1e3 for i in c])
        print(f"{what:32s} {kb} KB each: " + "  ".join(f"{K}: {np.median(t):.1f}" for K, t in T.items()), flush=True)
