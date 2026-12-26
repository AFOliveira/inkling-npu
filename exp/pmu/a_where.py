# on which core does each work group run? and does a kernel stay warm if an empty group is put in front of it to move it to another core?
import collections; L = base.L
SRC = open("exp/pmu/out/a_ic.cl").read() + r'''
uint __attribute__((overloadable)) intel_get_slice_id(void); uint __attribute__((overloadable)) intel_get_subslice_id(void); uint __attribute__((overloadable)) intel_get_eu_id(void);
int __builtin_IB_subslice_id(void) __attribute__((const)); int __builtin_IB_dual_subslice_id(void) __attribute__((const)); int __builtin_IB_slice_id(void) __attribute__((const)); int __builtin_IB_eu_id(void) __attribute__((const));
SG kernel void where(global int *A, int from) { if (get_local_id(0) == 0) { int g = get_group_id(0); A[from + g] = __builtin_IB_slice_id() * 100 + __builtin_IB_dual_subslice_id() * 10 + __builtin_IB_subslice_id(); } }
'''
for k in range(16): SRC += f"SG kernel void m{k}(global float *A, int me) {{ if (get_group_id(0) != me) return; float x = get_global_id(0) + {k}.5f, y = x * 1.0001f, z = x * .9f; A64 A64 A64 if (x + y == 12345.f) A[0] = z; }}\n"
r = L.g_program(SRC.encode(), b"-cl-std=CL3.0 -cl-mad-enable", b"exp/pmu/out/a_wh.bin")
if r < 0: print(L.g_msg().decode()[:1500])
else:
    A = L.g_alloc(1 << 16, 1); B = L.g_alloc(16 << 20, 0); L.g_use(r); a = np.ctypeslib.as_array((__import__("ctypes").c_int * 16384).from_address(A))
    def add(n, kinds, *v, gx, lx, par=0): w = np.array(v, np.uint64); return L.g_add(n.encode(), kinds, w.ctypes.data, gx, 1, lx, 1, par, 1, 64)
    for lx in (288, 16):
        for G in (1, 2, 3, 8, 16):
            c0 = L.g_count()
            for i in range(12): add("flush", b"pp", A + 32768, B, gx=1024 * 16, lx=16); add("where", b"pi", A, i * 16, gx=G * lx, lx=lx)
            L.g_run(c0, L.g_count(), 1, 0); print(f"groups of {lx // 16} threads, {G} per call, core of each group in 12 calls:", " | ".join(",".join(map(str, a[i * 16:i * 16 + G])) for i in range(12)))
    for K in (1, 4, 8, 16):
        for spread in (0, 1):
            c, c0 = [], L.g_count()
            for rep in range(max(3, 48 // K)):
                for k in range(K): add("flush", b"pp", A + 32768, B, gx=1024 * 16, lx=16); c.append(add(f"m{k}", b"pi", A + 32768, k % 8 if spread else 0, gx=8 * 288, lx=288))
            d = []
            for _ in range(4): L.g_run(c0, c[-1] + 1, 1, 1); sp = L.g_spans(); d += [(sp[2 * i + 1] - sp[2 * i]) / 1e3 for i in c[max(K, 4):]]
            print(f"{K} kernels of 7.7 KB in turn, {'each with its own group number' if spread else 'always group 0'}: {np.median(d):.1f} us", flush=True)
