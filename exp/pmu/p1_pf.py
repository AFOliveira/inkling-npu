# do prefetch messages work on this chip if they may fill the first-level cache too? Each thread asks for 4.6 KB of fresh weights, waits, then reads them step by step as `up` does; cycles for that
L = base.L; SRC = r'''
#define SG __attribute__((intel_reqd_sub_group_size(16)))
ulong __attribute__((overloadable)) intel_get_cycle_counter(void); void __builtin_IB_lsc_prefetch_global_ulong8(const __global ulong8 *base, int off, int cache);
#define L get_sub_group_local_id()
#define PRE(C) for (int i = 0; i < 5; i++) __builtin_IB_lsc_prefetch_global_ulong8((const global ulong8 *)(p + i * 1024) + L, 0, C);
SG kernel void pft(global const uchar *W, global volatile int *R, int mode, int reps, int spin) {
  int g = get_group_id(0), n = get_num_groups(0); uint z = 0; ulong sum = 0, ask = 0;
  for (int r = 0; r < reps; r++) {
    global const uchar *p = W + (long)(r * n + g) * 4608; ulong t = intel_get_cycle_counter();
    if (mode == 1) PRE(2) else if (mode == 2) PRE(4) else if (mode == 3) PRE(3) else if (mode == 4) PRE(6) else if (mode == 5) PRE(7) else if (mode == 6) { uint8 a = 0; for (int i = 0; i < 9; i++) a ^= intel_sub_group_block_read8((global const uint *)(p + i * 512)); z ^= a.s0 ^ a.s1 ^ a.s2 ^ a.s3 ^ a.s4 ^ a.s5 ^ a.s6 ^ a.s7; if (sub_group_any(z == 0x12345678)) break; }
    ulong u = intel_get_cycle_counter(); ask += u - t; int s = 0; __attribute__((opencl_unroll_hint(1))) for (; s < 1000000 && intel_get_cycle_counter() - t < (ulong)spin; s++) ;
    ulong t0 = intel_get_cycle_counter();
    __attribute__((opencl_unroll_hint(1))) for (int c = 0; c < 9; c++) { uint8 a = intel_sub_group_block_read8((global const uint *)(p + c * 512)); z ^= a.s0 ^ a.s1 ^ a.s2 ^ a.s3 ^ a.s4 ^ a.s5 ^ a.s6 ^ a.s7; if (sub_group_any(z == 0x12345678)) break; }
    sum += intel_get_cycle_counter() - t0; }
  if (!L) { atomic_add(R, (int)(sum / reps)); atomic_add(R + 1, (int)(ask / reps)); if (z == 0x1234567) R[2] = 1; }
}'''
R = base.buf((1024,), np.int32); k = L.g_program(SRC.encode(), b"-cl-std=CL3.0 -cl-intel-256-GRF-per-thread", b"exp/pmu/out/p1_pf.bin"); print(L.g_msg().decode()[:1500]) if k < 0 else None; at = 0
for th in (32, 128, 256):
    for spin in (4000, 20000):
        o = []
        for name, mode in (("nothing", 0), ("L1UC L3C", 1), ("L1C L3C", 2), ("L1C L3UC", 3), ("L1S L3C", 4), ("L1IAR L3C", 5), ("real loads", 6)):
            reps = 24; at += 1; v = np.array([base.EW[1 + at % 20] + (at // 20) * 64 * 1024 * 1024, R.ctypes.data, mode, reps, spin], np.uint64); c = L.g_add(b"pft", b"ppiii", v.ctypes.data, th * 16, 1, 16, 1, 0, 1, 64); R[:] = 0; L.g_run(c, c + 1, 1, 0); o.append(f"{name} {R[0] / th:.0f} (asking {R[1] / th:.0f})")
        print(f"{th} threads, {spin} cycles later: " + "   ".join(o), flush=True)
