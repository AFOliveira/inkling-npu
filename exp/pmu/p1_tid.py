# which thread numbers an engine's threads have with 256 registers each (4 per engine) and with 128 (8), and how the threads of a kernel spread over engines
L = base.L; import importlib; SRC = r'''
#define SG __attribute__((intel_reqd_sub_group_size(16)))
uint __builtin_IB_eu_thread_id(void); uint __builtin_IB_eu_id(void); uint __builtin_IB_subslice_id(void); uint __builtin_IB_slice_id(void);
SG kernel void tid(global const uint *W, global volatile int *R, int n) {
  uint t = __builtin_IB_eu_thread_id(), e = __builtin_IB_eu_id(), s = __builtin_IB_subslice_id(), c = __builtin_IB_slice_id(); uint a = 0; for (int i = 0; i < n; i++) a ^= intel_sub_group_block_read(W + ((get_group_id(0) * 7919 + i * 911) & 0xFFFFF) * 16);
  if (get_sub_group_local_id() == 0) { atomic_inc(R + (t & 15)); atomic_inc(R + 16 + (e & 31)); atomic_inc(R + 48 + (s & 31)); atomic_inc(R + 80 + (c & 7)); atomic_inc(R + 128 + ((c & 1) * 1024 + (s & 7) * 128 + (e & 15) * 8 + (t & 7))); R[4000] = a; }
}'''
R = base.buf((4096,), np.int32)
for name, o, th in (("256 registers", b"-cl-std=CL3.0 -cl-intel-256-GRF-per-thread", 512), ("128 registers", b"-cl-std=CL3.0", 1024)):
    if L.g_program(SRC.encode(), o, f"exp/pmu/out/p1_tid{th}.bin".encode()) < 0: print(L.g_msg().decode()[:800]); break
    v = np.array([base.EW[2], R.ctypes.data, 2000], np.uint64); c = L.g_add(b"tid", b"ppi", v.ctypes.data, th * 16, 1, 16, 1, 0, 1, 64); R[:] = 0; r = L.g_run(c, c + 1, 1, 0); x = R[128:128 + 2048].reshape(2, 8, 16, 8)
    print(name, "run", r, "thread ids", {i: int(n) for i, n in enumerate(R[:16]) if n}, "engines", {i: int(n) for i, n in enumerate(R[16:48]) if n}, "cores", {i: int(n) for i, n in enumerate(R[48:80]) if n}, "slices", {i: int(n) for i, n in enumerate(R[80:88]) if n})
    y = x.reshape(-1, 8); y = y[y.sum(1) > 0]; print("  engines used", len(y), " threads per engine", np.unique(y.sum(1), return_counts=True), " patterns", {tuple(map(int, k)): int(n) for k, n in zip(*np.unique(y, axis=0, return_counts=True))} if len(np.unique(y, axis=0)) < 12 else "many")
