# does a prefetch bring data into the GPU cache on this chip?
L = base.L; SRC = open("src/gpu.cl").read().replace("#define F8(x) convert_float8(x)\n", open("exp/pmu/pf.txt").read()) + r'''
SG kernel void rdc(global const uchar *W0, global float *Y, int kb, int rep) { uint8 a = 0; int n = get_num_groups(0), me = get_group_id(0); for (int r = 0; r < rep; r++) for (int i = me; i < kb * 2; i += n) a ^= intel_sub_group_block_read8((global const uint *)(W0 + (long)i * 512)); if ((a.s0 ^ a.s1 ^ a.s2 ^ a.s3 ^ a.s4 ^ a.s5 ^ a.s6 ^ a.s7) == 12345) Y[0] = 1; }
SG kernel void pf(global const uchar *W0, global float *Y, int kb, int rep) { for (int i = get_group_id(0); i < kb; i += get_num_groups(0)) ahead(W0 + (long)i * 1024, 1); }
'''; L.g_program(SRC.encode(), b"-cl-std=CL3.0 -DMT=64 -DRR=128 -DFLOOR=8192 -DPFC=LSC_LDCC_L1UC_L3C", b"exp/pmu/out/m14.bin") >= 0 or print(L.g_msg()); Y = L.g_alloc(4096, 0); small = L.g_alloc(1 << 20, 0); big = base.EW[2]
def add(n, p, kb, rep, th=1024): v = np.array([p, Y, kb, rep], np.uint64); return L.g_add(n, b"ppii", v.ctypes.data, th * 16, 1, 16, 1, 0, 1, 64)
for name, mid in (("nothing", None), ("prefetch", (b"pf", small, 1024, 1)), ("prefetch, 128 threads", (b"pf", small, 1024, 1, 128)), ("real read", (b"rdc", small, 1024, 1)), ("real read, 128 threads", (b"rdc", small, 1024, 1, 128))):
    k = []
    for _ in range(10): k.append([add(b"rdc", big, 19296, 1), mid and add(*mid), add(b"rdc", big + 100000000, 512, 1), add(b"rdc", small, 1024, 1)])
    t, u = [], []
    for _ in range(4):
        L.g_run(k[0][0], k[-1][-1] + 1, 1, 1); sp = L.g_spans(); t += [(sp[2 * c[3] + 1] - sp[2 * c[3]]) / 1e3 for c in k]; u += [(sp[2 * c[1] + 1] - sp[2 * c[1]]) / 1e3 for c in k if mid]
    print(f"{name:24s} took {np.median(u) if u else 0:.1f} us; reading 1 MB afterwards {np.median(t):.1f} us")
