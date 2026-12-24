# how fast can 1, 2, 4, 8 of the GPU's cores read? from memory, and from data that is already in the GPU cache
L = base.L; e = load("src"); src = open("src/gpu.cl").read() + r'''
SG kernel void rdc(global const uchar *W0, global float *Y, int kb, int rep) { uint8 a = 0; int n = get_num_groups(0) * get_num_sub_groups(), me = get_group_id(0) * get_num_sub_groups() + get_sub_group_id(); for (int r = 0; r < rep; r++) for (int i = me; i < kb * 2; i += n) a ^= intel_sub_group_block_read8((global const uint *)(W0 + (long)i * 512)); if ((a.s0 ^ a.s1 ^ a.s2 ^ a.s3 ^ a.s4 ^ a.s5 ^ a.s6 ^ a.s7) == 12345) Y[0] = 1; }
'''; e.ok(L.g_program(src.encode(), b"-cl-std=CL3.0 -cl-mad-enable -cl-no-signed-zeros -DMT=64 -DRR=128 -DFLOOR=8192", b"exp/pmu/out/m9.bin")); Y = L.g_alloc(4096, 0); N = 30
def add(name, args, gx, gy, lx): args = [x if isinstance(x, tuple) else ("p", x) for x in args]; v = np.array([x[1] for x in args], np.uint64); return e.ok(L.g_add(name.encode(), "".join(x[0] for x in args).encode(), v.ctypes.data, gx, gy, lx, 1, 0, 1, 64))
def run(kb, cores, threads, rep, same):
    k = [add("rdc", (base.EW[7] + (0 if same else i * kb * 1024 * 3), Y, ("i", kb), ("i", rep)), cores * threads * 16, 1, threads * 16) for i in range(N)]; t = []
    for _ in range(8): q = pc(); L.g_run(k[0], k[-1] + 1, 1, 0); t.append(pc() - q)
    return kb * 1024 * rep / (np.median(t) / N - 2e-6) / 1e9
for kb in (576, 2304): print(f"memory, {kb} KB: " + "  ".join(f"{c} cores x {th} threads {run(kb, c, th, 1, False):.0f} GB/s" for c, th in ((1, 36), (1, 64), (2, 64), (4, 64), (8, 64), (16, 64), (36, 16), (128, 4))))
for kb in (128, 1024): print(f"GPU cache, {kb} KB read 16 times: " + "  ".join(f"{c} x {th} {run(kb, c, th, 16, True):.0f}" for c, th in ((1, 18), (1, 64), (2, 64), (4, 64), (8, 64))) + " GB/s")
