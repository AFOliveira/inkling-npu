# cache levels: 1024 threads read the same block of `kb` KB again and again (256 bytes per read, each thread starts elsewhere), as USM pointer and with compiler cache options
L = base.L; ct = __import__("ctypes"); B = L.g_alloc(16 << 20, 0); Z = L.g_alloc(1 << 20, 0)
src = """
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
__attribute__((intel_reqd_sub_group_size(16))) kernel void rd(global const ushort *B, global uint *Z, int n, int rounds) {
  int s = get_group_id(0) * 7919 % n; ushort8 a = 0; uint l = get_sub_group_local_id();
  __attribute__((opencl_unroll_hint(1))) for (int i = 0; i < rounds; i++) { a ^= intel_sub_group_block_read_us8(B + s * 128); s++; if (s == n) s = 0; }
  uint2 b = as_uint2(a.lo ^ a.hi); if (b.x == 0x12345 && b.y == 7) Z[l] = 1; }"""
for name, o in (("default", ""), ("L1 off", "-cl-load-cache-default=2"), ("L1 on", "-cl-load-cache-default=4")):
    assert L.g_program(src.encode(), ("-cl-std=CL3.0 " + o).encode(), f"{D}/out/l1_{hashlib.sha1((o + src).encode()).hexdigest()[:10]}.bin".encode()) >= 0, L.g_msg().decode()[:800]
    out = []
    for kb in (8, 32, 64, 128, 192, 256, 512, 1024, 2048, 3072, 4096, 8192):
        n = kb * 4; R = 1024; x = np.array([B, Z, n, R], np.uint64); k = L.g_add(b"rd", b"ppii", x.ctypes.data, 1024 * 16, 1, 16, 1, 0, 1, 64); assert k >= 0, L.g_msg(); t = []
        for _ in range(5): L.g_run(k, k + 1, 1, 1); sp = L.g_spans(); t.append(sp[2 * k + 1] - sp[2 * k])
        out.append(f"{kb}K {1024 * R * 256 / np.median(t):.0f}"); L.g_drop(k, k + 1)
    print(f"{name:8s} GB/s: " + "  ".join(out))
