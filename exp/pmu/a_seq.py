# the same kernel 120 times in a row, then 8 kernels in turn: time of every single call, us
L = base.L
SRC = "#define SG __attribute__((intel_reqd_sub_group_size(16)))\n#define A1 x = x * y + z; z = z * x + y; y = y * z + x;\n#define A8 A1 A1 A1 A1 A1 A1 A1 A1\n#define A64 A8 A8 A8 A8 A8 A8 A8 A8\n"
for k in range(24): SRC += f"SG kernel void b{k}(global float *A) {{ float x = get_global_id(0) + {k}.5f, y = x * 1.0001f, z = x * .9f; A64 A64 A64 if (x + y == 12345.f) A[0] = z; }}\n"
r = L.g_program(SRC.encode(), b"-cl-std=CL3.0 -cl-mad-enable", b"exp/pmu/out/a_sq.bin"); A = L.g_alloc(4096, 0); L.g_use(r)
def add(n, gx=288, lx=288): v = np.array([A], np.uint64); return L.g_add(n.encode(), b"p", v.ctypes.data, gx, 1, lx, 1, 0, 1, 64)
for K, N in ((1, 120), (2, 120), (4, 120), (8, 120)):
    c = [add(f"b{i % K}") for i in range(N)]
    for r in range(3): L.g_run(c[0], c[-1] + 1, 1, 1)
    sp = L.g_spans(); d = [(sp[2 * i + 1] - sp[2 * i]) / 1e3 for i in c]; g = [(sp[2 * i + 2] - sp[2 * i + 1]) / 1e3 for i in c[:-1]]
    print(f"{K} in turn:", " ".join(f"{x:.0f}" for x in d)); print("   gaps:", " ".join(f"{x:.0f}" for x in g), flush=True)
