# how fast do a running GPU kernel and a CPU thread see each other's writes in shared memory; can both claim from one counter
import ctypes as ct; C = ct.CDLL("exp/pmu/out/libeping.so"); L = base.L; V = ct.c_void_p; C.pong_start.argtypes = [V, V, ct.c_int, ct.c_int, ct.c_int, ct.c_double]; C.pong_stop.argtypes = [V]; C.claim_start.argtypes = [V, ct.c_int, V, ct.c_int, V, ct.c_double]
# capabilities, asked from the driver itself
O = ct.CDLL("libOpenCL.so.1"); pf = (V * 8)(); n = ct.c_uint(); O.clGetPlatformIDs(8, pf, ct.byref(n))
for p in pf[:n.value]:
    d = V()
    if O.clGetDeviceIDs(V(p), ct.c_ulong(4), 1, ct.byref(d), None): continue
    x = ct.c_ulong()
    for name, k in dict(host=0x4190, device=0x4191, shared=0x4192, cross=0x4193, system=0x4194, svm=0x1053).items(): x.value = 0; O.clGetDeviceInfo(d, k, 8, ct.byref(x), None); print(f"{name}: {x.value:#x} " + (",".join(w for i, w in enumerate(("access", "atomic", "concurrent", "concurrent atomic")) if x.value >> i & 1) if name != "svm" else ",".join(w for i, w in enumerate(("coarse", "fine buffer", "fine system", "atomics")) if x.value >> i & 1)), end="; ")
    b = ct.create_string_buffer(8192); O.clGetDeviceInfo(d, 0x1030, 8192, b, None); print("\n", " ".join(w for w in b.value.decode().split() if "usm" in w or "unified" in w or "svm" in w or "global_float" in w))
SRC = r'''
// n round trips: write i, wait until the CPU answers i. HOW 0: volatile load and store, 1: atomics
kernel __attribute__((intel_reqd_sub_group_size(16))) void ping(global volatile int *a, global volatile int *b, int n, global int *out) {
  int i, k = 0, all = 0; if (get_sub_group_local_id() == 0) { for (i = 1; i <= n; i++) {
#if HOW
    atomic_store_explicit((global atomic_int *)a, i, memory_order_seq_cst, memory_scope_all_svm_devices); for (k = 0; k < 20000 && atomic_load_explicit((global atomic_int *)b, memory_order_seq_cst, memory_scope_all_svm_devices) < i; k++);
#elif 1
    atomic_xchg(a, i); for (k = 0; k < 20000 && atomic_add(b, 0) < i; k++);
#endif
    all += k; if (k == 20000) break; } out[0] = i - 1; out[1] = all; }
}
kernel __attribute__((intel_reqd_sub_group_size(16))) void claimg(global volatile int *c, int end, global uchar *seen, global int *no) {
  LOOP for (int r = 0; r < 100000; r++) { int v = 0; if (get_sub_group_local_id() == 0) v = atomic_inc(c); v = sub_group_broadcast(v, 0); if (v >= end) return; if (get_sub_group_local_id() == 0) seen[v]++; int s = v; for (int j = 0; j < 60; j++) s = s * 7 + j; if (s == 12345) no[0] = s; }
}
'''.replace("LOOP", "__attribute__((opencl_unroll_hint(1)))")
def arr(n, t): p = L.g_alloc(n * np.dtype(t).itemsize + 4095 & ~4095, 1); return np.ctypeslib.as_array((ct.c_uint8 * (n * np.dtype(t).itemsize)).from_address(p)).view(t)
A, B, OUT = arr(1024, np.int32), arr(1024, np.int32), arr(16, np.int32); adr = lambda a: a.ctypes.data
def add(name, args, gx, lx=16): v = np.array([x[1] if isinstance(x, tuple) else x for x in args], np.uint64); r = L.g_add(name.encode(), "".join("i" if isinstance(x, tuple) else "p" for x in args).encode(), adr(v), gx, 1, lx, 1, 0, 1, 256); assert r >= 0, L.g_msg(); return r
us = np.zeros(2)
for how in (0, 1):
    r = L.g_program(SRC.encode(), f"-cl-std=CL3.0 -DHOW={how}".encode(), f"exp/pmu/out/e_ping{how}_{hashlib.sha1(SRC.encode()).hexdigest()[:8]}.bin".encode()); assert r >= 0, L.g_msg()[:1500]
    N = 500; c = add("ping", (adr(A), adr(B), ("i", N), adr(OUT)), 16)
    for cpu, nm in ((2, "P"), (13, "E"), (20, "LP-E")):
        for fl in (0, 1):
            A[:] = 0; B[:] = 0; OUT[:] = 0; C.pong_start(adr(A), adr(B), N, cpu, fl, 3e5); time.sleep(.02); t = pc(); L.g_run(c, c + 1, 1, 0); dt = pc() - t; g = C.pong_stop(adr(us))
            print(f"{'atomics' if not how else 'C11 atomics'}, {nm} core{', flushing' if fl else ''}: {OUT[0]} of {N} round trips, CPU saw {g}; {(us[1]-us[0])/max(1, N-1):.2f} us per round trip; GPU looked {OUT[1]/max(1, OUT[0]):.1f} times", flush=True)
c = add("claimg", (adr(A), ("i", 20000), 0, adr(OUT)), 16) if 0 else None
END = 20000; SG_, SC = arr(END, np.uint8), np.zeros((8, END), np.uint8); c = add("claimg", (adr(A), ("i", END), adr(SG_), adr(OUT)), 256 * 16)
for cpus in ((13, 14, 15, 16), (20, 21)):
    A[:] = 0; SG_[:] = 0; SC[:] = 0; a = np.array(cpus, np.int32); C.claim_start(adr(A), END, adr(a), len(a), adr(SC), 2e5); time.sleep(.02); t = pc(); L.g_run(c, c + 1, 1, 0); dt = pc() - t; k = C.claim_stop(); s = SG_.astype(int) + SC.sum(0); print(f"one counter, CPU {cpus}: CPU got {k}, GPU {int(SG_.sum())} of {END}; claimed exactly once: {int((s == 1).sum())}; twice {int((s > 1).sum())}, never {int((s == 0).sum())}; {dt*1e6:.0f} us")
