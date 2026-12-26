# instruction cache: K different kernels of straight-line code in turn, with or without a kernel in between that pushes everything out of the GPU's L3. us per kernel once each has been seen
L = base.L
SRC = "#define SG __attribute__((intel_reqd_sub_group_size(16)))\n#define A1 x = x * y + z; z = z * x + y; y = y * z + x;\n#define A8 A1 A1 A1 A1 A1 A1 A1 A1\n#define A64 A8 A8 A8 A8 A8 A8 A8 A8\n"
N = 32
for k in range(N): SRC += f"SG kernel void k{k}(global float *A) {{ float x = get_global_id(0) + {k}.5f, y = x * 1.0001f, z = x * .9f; A64 A64 A64 if (x + y == 12345.f) A[0] = z; }}\n"
SRC += "SG kernel void flush(global uint *A, global const uint *B) { uint8 z = 0; int g = get_group_id(0); for (int i = 0; i < 32; i++) z ^= intel_sub_group_block_read8(B + (g * 32 + i) * 128); if (z.s0 + z.s3 == 0x12345678) A[0] = 1; }\n"
open("exp/pmu/out/a_ic.cl", "w").write(SRC)
r = L.g_program(SRC.encode(), b"-cl-std=CL3.0 -cl-mad-enable", b"exp/pmu/out/a_ic2.bin"); r >= 0 or print(L.g_msg()); A = L.g_alloc(4096, 0); B = L.g_alloc(16 << 20, 0); L.g_use(r); c0 = L.g_count()
def add(n, kinds, *a, gx, lx): v = np.array(a, np.uint64); return L.g_add(n.encode(), kinds, v.ctypes.data, gx, 1, lx, 1, 0, 1, 64)
for fl in (0, 1):
    out = []
    for K in (1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32):
        c, a0 = [], L.g_count()
        for rep in range(max(3, 48 // K)):
            for k in range(K):
                if fl: add("flush", b"pp", A, B, gx=1024 * 16, lx=16)
                c.append(add(f"k{k}", b"p", A, gx=288, lx=288))
        d = []
        for _ in range(4): L.g_run(a0, c[-1] + 1, 1, 1); sp = L.g_spans(); d += [(sp[2 * i + 1] - sp[2 * i]) / 1e3 for i in c[max(K, 4):]]
        out.append(f"{K}: {np.median(d):.1f}")
    print("L3 pushed out in between;" if fl else "nothing in between;      ", "kernels in turn: us  " + "  ".join(out), rd("/sys/class/drm/card1/gt_act_freq_mhz"), "MHz", flush=True)
