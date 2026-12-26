# 24 pieces of code: as 24 kernels, or as branches of one kernel (contiguous code). us per call after K others
L = base.L
SRC = "#define SG __attribute__((intel_reqd_sub_group_size(16)))\n#define A1 x = x * y + z; z = z * x + y; y = y * z + x;\n#define A8 A1 A1 A1 A1 A1 A1 A1 A1\n#define A64 A8 A8 A8 A8 A8 A8 A8 A8\n"; BODY = {"s": "A8 A8 A8 A8", "m": "A64", "b": "A64 A64 A64"}
for n, b in BODY.items():
    for k in range(24): SRC += f"SG kernel void {n}{k}(global float *A, int w) {{ float x = get_global_id(0) + {k}.5f, y = x * 1.0001f, z = x * .9f; {b} if (x + y == 12345.f) A[0] = z; }}\n"
    SRC += f"SG kernel void u{n}(global float *A, int w) {{ switch (w) {{\n" + "".join(f"case {k}: {{ float x = get_global_id(0) + {k}.5f, y = x * 1.0001f, z = x * .9f; {b} if (x + y == 12345.f) A[{k}] = z; break; }}\n" for k in range(24)) + "} }\n"
r = L.g_program(SRC.encode(), b"-cl-std=CL3.0 -cl-mad-enable", b"exp/pmu/out/a_ub.bin"); r >= 0 or print(L.g_msg()); A = L.g_alloc(4096, 0); L.g_use(r)
def add(n, w): v = np.array([A, w], np.uint64); return L.g_add(n.encode(), b"pi", v.ctypes.data, 288, 1, 288, 1, 0, 1, 64)
for n, kb in (("s", 1.6), ("m", 2.9), ("b", 7.7)):
    for one in (0, 1):
        T, J = {}, {}
        for K in (1, 2, 4, 6, 8, 12, 16, 24):
            c0 = L.g_count(); c = [add("u" + n if one else f"{n}{k}", k) for rep in range(max(2, 24 // K) + 1) for k in range(K)]; J[K] = (c0, c[-1] + 1, c[K:])
        for _ in range(5):
            for K, (a, b, c) in J.items(): L.g_run(a, b, 1, 1); sp = L.g_spans(); T.setdefault(K, []).extend([(sp[2 * i + 1] - sp[2 * i]) / 1e3 for i in c])
        print(f"{kb} KB each, {'branches of one kernel' if one else 'separate kernels      '}: " + "  ".join(f"{K}: {np.median(t):.1f}" for K, t in T.items()), flush=True)
