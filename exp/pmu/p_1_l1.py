# what the load unit of a core delivers: 512 threads (256 registers) read blocks of B bytes again and again from a region of S KB, with loads in flight at once. args: none
L = base.L; import itertools; SRC = r'''
#define SG __attribute__((intel_reqd_sub_group_size(16)))
#define RD_(n) intel_sub_group_block_read##n((global const uint *)(W + (p & mask)))
#define RD(n) RD_(n)
SG kernel void l1(global const char *W, global uint *R, int n, int mask, int step) {
  uint p = get_group_id(0) * START; uint8 z = 0;
  __attribute__((opencl_unroll_hint(1))) for (int i = 0; i < n; i++) { TYPE a[K]; __attribute__((opencl_unroll_hint(K))) for (int k = 0; k < K; k++) { a[k] = RD(NUM); p += step; } __attribute__((opencl_unroll_hint(K))) for (int k = 0; k < K; k++) z ^= WIDE(a[k]); }
  if ((z.s0 ^ z.s1 ^ z.s2 ^ z.s3 ^ z.s4 ^ z.s5 ^ z.s6 ^ z.s7) == 0x12345678) R[get_sub_group_local_id()] = z.s0; }
'''
W = base.EW[3]; R = base.buf((4096,), np.uint32); t0 = pc()
for B, K, wide in ((64, 8, "(uint8)(x, 0, 0, 0, 0, 0, 0, 0)"), (128, 8, "(uint8)(x, 0, 0, 0, 0, 0, 0)"), (256, 4, "(uint8)(x, 0, 0, 0, 0)"), (256, 8, "(uint8)(x, 0, 0, 0, 0)"), (512, 4, "(x)")):
    n = B // 64; o = f"-cl-std=CL3.0 -cl-intel-256-GRF-per-thread -DK={K} -DNUM={'' if n == 1 else n} -DTYPE=uint{'' if n == 1 else n} -DSTART={B * 7} -DWIDE(x)={wide.replace(' ', '')}"
    if L.g_program(SRC.encode(), o.encode(), f"exp/pmu/out/p1l_{B}_{K}.bin".encode()) < 0: print(L.g_msg().decode()[:800]); break
    out = []
    for S in (16, 64, 128, 1024, 2048):
        it = max(1, (1 << 20) // (B * K)); v = np.array([W, R.ctypes.data, it, S * 1024 - 1, B], np.uint64); c = L.g_add(b"l1", b"ppiii", v.ctypes.data, 512 * 16, 1, 16, 1, 0, 1, 64); best = 1e9; L.g_run(c, c + 1, 1, 1)
        for r in range(4): L.g_run(c, c + 1, 1, 1); s = L.g_spans(); best = min(best, int(s[2 * c + 1] - s[2 * c]))
        out.append(f"{S} KB {512 * it * B * K / best:.0f}")
    print(f"{B} B x {K} in flight: GB/s " + "  ".join(out), rd("/sys/class/drm/card1/gt_act_freq_mhz"), "MHz", f"{pc() - t0:.0f} s", flush=True)
