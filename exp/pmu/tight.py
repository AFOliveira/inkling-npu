import re
cl("#define F8(x) convert_float8(x)\n", "#define F8(x) convert_float8(x)\n#define LOOP __attribute__((opencl_unroll_hint(1)))      /* keep the code small: everything a layer visit runs has to fit in the 96 KB instruction cache */\n")
g = F["gpu.cl"]
for a, n in (("  for (int c = 0; c < H; c += 256) { half8 u = RH8(d + c)", 1), ("  for (int c = 0; c < H; c += 256) { half8 u = RH8(w + c)", 1), ("float a = 0; for (int c = 0; c < H; c += 256) { half8 u = RH8(w + c)", 1), ("for (int c = 0; c < 9; c++) { half8 ev[N]", 1), ("for (int c = 0; c < 9; c++) { half8 z[N]", 1), ("  for (int c = 0; c < cols; c += 128) { half8 w[4]", 1), ("  for (int k = 0; k < 8; k++) { float m = fmax(", 1), ("    for (int k = 0; k < 4; k++) { float8 a = RF8(tap", 1)):
    assert g.count(a) == n, (a, g.count(a)); g = g.replace(a, a.replace("for (", "LOOP for (", 1))
F["gpu.cl"] = g
if GU:
    cl("  UP(0, 0) UP(0, 8) UP(1, 0) UP(1, 8) UP(2, 0) UP(2, 8) UP(3, 0) UP(3, 8)\n", "  LOOP for (int q = 0; q < 4; q++) { float zq = z[q]; UP(0) UP(8) }\n")
    i = g.index("#define ZR(q, e)"); j = g.index("  UP(0, 0)"); g = F["gpu.cl"]
    F["gpu.cl"] = g[:i] + '''#define ZR(e) (float8)(sub_group_broadcast(zq, e), sub_group_broadcast(zq, e + 1), sub_group_broadcast(zq, e + 2), sub_group_broadcast(zq, e + 3), sub_group_broadcast(zq, e + 4), sub_group_broadcast(zq, e + 5), sub_group_broadcast(zq, e + 6), sub_group_broadcast(zq, e + 7))
#define UP(e) { float8 y = ZR(e); f += sum8(F8(RH8(w + (q * 16 + e) * 16)) * y); g += sum8(F8(RH8(w + 64 * H + (q * 16 + e) * 16)) * y); }
''' + g[j:]
if AT:
    cl("half z = qh[j].s##c;", "half z = qh[j][c];"); cl("#define KDD(c) KD(c, 0) KD(c, 8)\n    KDD(0) KDD(1) KDD(2) KDD(3) KDD(4) KDD(5) KDD(6) KDD(7)\n", "    LOOP for (int c = 0; c < 8; c++) { KD(c, 0) KD(c, 8) }\n")
    cl("VD(0) VD(1) VD(2) VD(3) VD(4) VD(5) VD(6) VD(7) VD(8) VD(9) VD(10) VD(11) VD(12) VD(13) VD(14) VD(15) }", "LOOP for (int i = 0; i < 16; i += 4) { VD((i)) VD((i + 1)) VD((i + 2)) VD((i + 3)) } }")
