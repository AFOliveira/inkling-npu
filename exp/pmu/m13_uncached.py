# do reads through an uncached view leave the GPU cache alone, and are they as fast?
L = base.L; e = load("src"); SRC = open("src/gpu.cl").read() + r'''
SG kernel void rdc(global const uchar *W0, global float *Y, int kb, int rep) { uint8 a = 0; int n = get_num_groups(0), me = get_group_id(0); for (int r = 0; r < rep; r++) for (int i = me; i < kb * 2; i += n) a ^= intel_sub_group_block_read8((global const uint *)(W0 + (long)i * 512)); if ((a.s0 ^ a.s1 ^ a.s2 ^ a.s3 ^ a.s4 ^ a.s5 ^ a.s6 ^ a.s7) == 12345) Y[0] = 1; }
'''; e.ok(L.g_program(SRC.encode(), b"-cl-std=CL3.0 -cl-mad-enable -cl-no-signed-zeros -DMT=64 -DRR=128 -DFLOOR=8192", b"exp/pmu/out/m13.bin")); Y = L.g_alloc(4096, 0); small = L.g_alloc(1 << 20, 0)
def add(p, kind, kb, rep, th=1024): v = np.array([p, Y, kb, rep], np.uint64); return e.ok(L.g_add(b"rdc", (kind + "pii").encode(), v.ctypes.data, th * 16, 1, 16, 1, 0, 1, 64))
for how, name in ((None, "pointer as now"), (0, "plain view"), (1, "uncached, surface"), (2, "uncached, resource"), (3, "uncached, public property")):
    if how is None: big, kind = base.AW[2], "p"
    else:
        big, kind = L.g_view(base.AW[2], 8576 * 2304, how), "m"
        if not big: print(name, "refused:", L.g_msg().decode()); continue
    k = []; 
    for _ in range(8): k += [add(small, "p", 1024, 1), add(big, kind, 19296, 1), add(small, "p", 1024, 1), add(small, "p", 1024, 1), add(big, kind, 1024, 1), add(big, kind, 1024, 4)]
    t = [[] for _ in range(6)]
    for _ in range(5):
        L.g_run(k[0], k[-1] + 1, 1, 1); sp = L.g_spans()
        for i, c in enumerate(k): t[i % 6].append((sp[2 * c + 1] - sp[2 * c]) / 1e3)
    m = [np.median(x) for x in t]; print(f"{name:26s} 18.8 MB of weights {m[1]:.0f} us = {19296*1024/m[1]/1e3:.0f} GB/s; 1 MB of small data after them {m[2]:.1f} us, again {m[3]:.1f}; 1 MB of weights 1x {m[4]:.1f}, 4x {m[5]:.1f}")
