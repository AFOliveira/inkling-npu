# the same round trip with memory the GPU does not cache (buffer views marked uncached): plain loads and stores, block messages
import ctypes as ct; C = ct.CDLL("exp/pmu/out/libeping.so"); L = base.L; V = ct.c_void_p; C.pong_start.argtypes = [V, V, ct.c_int, ct.c_int, ct.c_int, ct.c_double]; C.pong_stop.argtypes = [V]
SRC = r'''
#define SG __attribute__((intel_reqd_sub_group_size(16)))
SG kernel void ping(global volatile int *a, global volatile int *b, int n, global int *out) {
  int i, k = 0, all = 0; for (i = 1; i <= n; i++) {
#if HOW == 0
    if (!get_sub_group_local_id()) a[0] = i; mem_fence(CLK_GLOBAL_MEM_FENCE); for (k = 0; k < LIM; k++) { int v = 0; if (!get_sub_group_local_id()) v = b[0]; if (sub_group_broadcast(v, 0) >= i) break; }
#elif HOW == 1
    intel_sub_group_block_write((global uint *)a, (uint)i); mem_fence(CLK_GLOBAL_MEM_FENCE); for (k = 0; k < LIM; k++) if (sub_group_broadcast(as_int(intel_sub_group_block_read((global const uint *)b)), 0) >= i) break;
#else
    if (!get_sub_group_local_id()) atomic_xchg(a, i); for (k = 0; k < LIM; k++) { int v = 0; if (!get_sub_group_local_id()) v = atomic_or(b, 0); if (sub_group_broadcast(v, 0) >= i) break; }
#endif
    all += k; if (k == LIM) break; }
  if (!get_sub_group_local_id()) { out[0] = i - 1; out[1] = all; }
}'''
M = 8 << 20; pa, pb, po = (L.g_alloc(M, 1) for _ in range(3)); at = lambda p: np.ctypeslib.as_array((ct.c_uint8 * 4096).from_address(p)).view(np.int32); A, B, OUT = map(at, (pa, pb, po)); us = np.zeros(2)
real = L.L if hasattr(L, "L") else L; va, vb = real.g_view(pa, M, 1), real.g_view(pb, M, 1); assert va and vb, L.g_msg()
for how in (0, 1, 2):
    for views, kinds in (("both uncached", "mm"), ("only the answer uncached", "pm")):
        r = L.g_program(SRC.encode(), f"-cl-std=CL3.0 -DHOW={how} -DLIM=20000".encode(), f"exp/pmu/out/e_flag{how}_{hashlib.sha1(SRC.encode()).hexdigest()[:8]}.bin".encode()); assert r >= 0, L.g_msg()[:1500]
        N = 300; v = np.array([va if kinds[0] == "m" else pa, vb, N, po], np.uint64); c = L.g_add(b"ping", (kinds + "ip").encode(), v.ctypes.data, 16, 1, 16, 1, 0, 1, 256); assert c >= 0, L.g_msg()
        for cpu, nm in ((2, "P"), (13, "E"), (20, "LP-E")):
            A[0] = B[0] = 0; OUT[:2] = 0; C.pong_start(pa, pb, N, cpu, 0, 3e5); time.sleep(.01); L.g_run(c, c + 1, 1, 0); g = C.pong_stop(us.ctypes.data); print(f"{('load/store', 'block messages', 'atomics')[how]}, {views}, {nm}: {OUT[0]} of {N}, CPU saw {g}" + (f"; {(us[1]-us[0])/(N-1):.2f} us per round trip, GPU looked {OUT[1]/max(1,OUT[0]):.1f} times" if g == N else ""), flush=True)
