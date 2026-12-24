# does a view show the same bytes as the pointer?
L = base.L; e = load("src"); SRC = open("src/gpu.cl").read() + "\nSG kernel void peek(global const uchar *W, global uint *Y, int off) { intel_sub_group_block_write8(Y + get_group_id(0) * 128, intel_sub_group_block_read8((global const uint *)(W + (long)off * 4096 + get_group_id(0) * 512))); }\n"
e.ok(L.g_program(SRC.encode(), b"-cl-std=CL3.0 -DMT=64 -DRR=128 -DFLOOR=8192", b"exp/pmu/out/c2.bin")); Y = e.buf((8192,), np.uint8)
def look(p, kind, off): v = np.array([p, Y.ctypes.data, off], np.uint64); k = e.ok(L.g_add(b"peek", (kind + "pi").encode(), v.ctypes.data, 128, 1, 16, 1, 0, 1, 64)); Y[:] = 0; L.g_run(k, k + 1, 1, 0); return Y[:4096].copy()
H = 2304
for name, p, n in (("attention, start", base.AW[3], 8576 * H), ("attention, output matrix", base.AW[3] + 8576 * H, 3072 * H), ("experts", base.EW[3], 128 * 3981312), ("output layer", base.WU, 201000 * H // 4096 * 4096)):
    v = L.g_view(p, n, 1); r = []
    for off in (0, 1, 100, n // 4096 - 1): a, b = look(p, "p", off), look(v, "m", off); r.append(f"{off}: {'same' if (a == b).all() else 'DIFFERENT'}")
    print(name, r, "view from the start of the allocation" if (look(v, "m", 0) == look(base.AW[3], "p", 0)).all() else "")
