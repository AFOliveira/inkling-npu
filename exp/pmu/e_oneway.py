# one direction at a time, during a kernel of about 1-3 ms: does the CPU see a GPU write before the kernel ends? does the GPU see a CPU write?
import ctypes as ct; C = ct.CDLL("exp/pmu/out/libeping2.so"); L = base.L; V = ct.c_void_p; C.one_start.argtypes = [V, V, ct.c_int, ct.c_double]; C.one_stop.restype = C.one_now.restype = ct.c_double
SRC = r'''
#define SG __attribute__((intel_reqd_sub_group_size(16)))
#if HOW == 3
uint __builtin_IB_lsc_load_global_uint(const __global uint *p, int o, int c); void __builtin_IB_lsc_store_global_uint(__global uint *p, int o, uint v, int c); void __builtin_IB_lsc_fence_global_untyped(int scope, int flush);
#define PUTF __builtin_IB_lsc_store_global_uint((global uint *)a, 0, 1, 1); __builtin_IB_lsc_fence_global_untyped(6, 0);
#define GETF __builtin_IB_lsc_load_global_uint((global const uint *)b, 0, 1)
#elif HOW == 2
#define PUTF atomic_xchg(a, 1);
#define GETF atomic_or(b, 0)
#else
#define PUTF a[0] = 1; mem_fence(CLK_GLOBAL_MEM_FENCE);
#define GETF b[0]
#endif
SG kernel void put(global volatile int *a, global volatile int *b, int n, global int *out) { int l = get_sub_group_local_id(), s = 1; if (!l) { PUTF } __attribute__((opencl_unroll_hint(1))) for (int i = 0; i < n * 40; i++) s = s * 7 + i; if (!l) { out[1] = s; out[0] = n; } }
SG kernel void get(global volatile int *a, global volatile int *b, int n, global int *out) { int l = get_sub_group_local_id(), k, y = 0; __attribute__((opencl_unroll_hint(1))) for (k = 0; k < n; k++) { int v = 0; if (!l) v = GETF; if (sub_group_broadcast(v, 0)) { y = 1; break; } } if (!l) { out[0] = y; out[1] = k; } }'''
M = 8 << 20; pa, pb, po = (L.g_alloc(M, 1) for _ in range(3)); at = lambda p: np.ctypeslib.as_array((ct.c_uint8 * 4096).from_address(p)).view(np.int32); A, B, OUT = map(at, (pa, pb, po)); real = L.L; va, vb = real.g_view(pa, M, 1), real.g_view(pb, M, 1)
for how, nm in ((0, "load/store"), (2, "atomics"), (3, "LSC messages, uncached in every level")):
    r = L.g_program(SRC.encode(), f"-cl-std=CL3.0 -DHOW={how}".encode(), f"exp/pmu/out/e_one{how}_{hashlib.sha1(SRC.encode()).hexdigest()[:8]}.bin".encode())
    if r < 0: print(nm, "does not compile:", L.g_msg().decode()[:400]); continue
    for view, k in (("pointer", "pp"), ("uncached view", "mm")):
        if how == 3 and k == "mm": continue
        v = np.array([pa if k == "pp" else va, pb if k == "pp" else vb, 12000, po], np.uint64); c = [L.g_add(x, (k + "ip").encode(), v.ctypes.data, 16, 1, 16, 1, 0, 1, 256) for x in (b"put", b"get")]; assert min(c) >= 0, L.g_msg(); z = []
        for i in range(4): A[0] = 0; C.one_start(pa, pb, 0, 5e4); time.sleep(.002); t0 = C.one_now(); L.g_run(c[0], c[0] + 1, 1, 0); t1 = C.one_now(); s = C.one_stop(); z.append(f"seen {s-t0:.0f} of {t1-t0:.0f} us" if s else "never")
        print(f"{nm}, {view}: GPU -> CPU: " + ", ".join(z[1:]), flush=True); z = []
        for i in range(4):
            B[0] = 0; OUT[:2] = 0; L.g_copy(pa, pb, 64); t0 = C.one_now(); C.one_start(pa, pb, 1, 400.); L.g_run(c[1], c[1] + 1, 1, 0); t1 = C.one_now(); s = C.one_stop(); z.append(f"{'seen' if OUT[0] else 'not seen'} after {OUT[1]} looks, written at {s-t0:.0f}, kernel over at {t1-t0:.0f} us")
        print(f"{nm}, {view}: CPU -> GPU: " + "; ".join(z[1:]), flush=True)
