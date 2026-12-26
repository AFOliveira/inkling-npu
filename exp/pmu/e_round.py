# round trips and a shared claim counter with LSC messages that pass every cache
import ctypes as ct; C = ct.CDLL("exp/pmu/out/libeping2.so"); L = base.L; V = ct.c_void_p; C.pong_start.argtypes = [V, V, ct.c_int, ct.c_int, ct.c_int, ct.c_double]; C.pong_stop.argtypes = [V]; C.claim_start.argtypes = [V, ct.c_int, V, ct.c_int, V, ct.c_double]
SRC = r'''
#define SG __attribute__((intel_reqd_sub_group_size(16)))
#define LOOP __attribute__((opencl_unroll_hint(1)))
uint __builtin_IB_lsc_load_global_uint(const __global uint *p, int o, int c); void __builtin_IB_lsc_store_global_uint(__global uint *p, int o, uint v, int c); void __builtin_IB_lsc_fence_global_untyped(int scope, int flush); int __builtin_IB_lsc_atomic_add_global_int(__global int *p, int o, int v, int c); int __builtin_IB_lsc_atomic_inc_global_int(__global int *p, int o, int c);
SG kernel void ping(global uint *a, global uint *b, int n, global int *out) {
  int i, k = 0, all = 0; LOOP for (i = 1; i <= n; i++) { if (!get_sub_group_local_id()) { __builtin_IB_lsc_store_global_uint(a, 0, i, 1); __builtin_IB_lsc_fence_global_untyped(6, 0); }
    LOOP for (k = 0; k < 3000; k++) { int v = 0; if (!get_sub_group_local_id()) v = __builtin_IB_lsc_load_global_uint(b, 0, 1); if (sub_group_broadcast(v, 0) >= i) break; } all += k; if (k == 3000) break; }
  if (!get_sub_group_local_id()) { out[0] = i - 1; out[1] = all; }
}
#ifdef CLAIM
SG kernel void claimg(global int *c, int end, global uchar *seen, global int *no) {
  LOOP for (int r = 0; r < 100000; r++) { int v = 0; if (!get_sub_group_local_id()) v = __builtin_IB_lsc_atomic_add_global_int(c, 0, 1, 1); v = sub_group_broadcast(v, 0); if (v >= end) return; if (!get_sub_group_local_id()) seen[v]++; int s = v; LOOP for (int j = 0; j < 60; j++) s = s * 7 + j; if (s == 12345) no[0] = s; }
}
#endif'''
def arr(n, t): p = L.g_alloc(n * np.dtype(t).itemsize + 4095 & ~4095, 1); return np.ctypeslib.as_array((ct.c_uint8 * (n * np.dtype(t).itemsize)).from_address(p)).view(t)
A, B, OUT = arr(1024, np.int32), arr(1024, np.int32), arr(16, np.int32); adr = lambda a: a.ctypes.data; us = np.zeros(2); N = 500
h = hashlib.sha1(SRC.encode()).hexdigest()[:8]; r = L.g_program(SRC.encode(), b"-cl-std=CL3.0", f"exp/pmu/out/e_rnd_{h}.bin".encode()); assert r >= 0, L.g_msg()[:900]
v = np.array([adr(A), adr(B), N, adr(OUT)], np.uint64); c = L.g_add(b"ping", b"ppip", v.ctypes.data, 16, 1, 16, 1, 0, 1, 256)
for cpu, nm in ((2, "P"), (13, "E"), (20, "LP-E")):
    for _ in range(2): A[0] = B[0] = 0; OUT[:2] = 0; C.pong_start(adr(A), adr(B), N, cpu, 0, 1e5); time.sleep(.005); L.g_run(c, c + 1, 1, 0); g = C.pong_stop(adr(us)); print(f"{nm} core: {OUT[0]} of {N} round trips, CPU saw {g}" + (f", {(us[1]-us[0])/(N-1):.2f} us each" if g == N else ""), flush=True)
r = L.g_program(SRC.encode(), b"-cl-std=CL3.0 -DCLAIM", f"exp/pmu/out/e_rndc_{h}.bin".encode())
if r < 0: print("uncached atomics do not compile:", L.g_msg().decode()[:500])
else:
    END = 20000; S = arr(END, np.uint8); SC = np.zeros((8, END), np.uint8); v = np.array([adr(A), END, adr(S), adr(OUT)], np.uint64); c = L.g_add(b"claimg", b"pipp", v.ctypes.data, 256 * 16, 1, 16, 1, 0, 1, 256)
    for cpus in ((), (13, 14, 15, 16), (20, 21)):
        A[:] = 0; S[:] = 0; SC[:] = 0; a = np.array(cpus or [0], np.int32); C.claim_start(adr(A), END, adr(a), len(cpus), adr(SC), 1e5); time.sleep(.005); t = pc(); L.g_run(c, c + 1, 1, 0); dt = pc() - t; k = C.claim_stop(); s = S.astype(int) + SC.sum(0); print(f"one counter, CPU {cpus}: CPU got {k}, GPU {int(S.sum())}; exactly once {int((s == 1).sum())}, more often {int((s > 1).sum())}, never {int((s == 0).sum())}; {dt*1e6:.0f} us", flush=True)
