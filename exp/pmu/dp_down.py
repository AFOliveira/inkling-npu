# `down` with 8-bit inputs: `act` turns the activations of every pair into bytes, a scale per 72 columns (lane)
c = F["gpu.cl"]
import re
i = c.index("#define ZAT(c)"); j = c.index("\n", i); c = c[:i] + "#define ZAT(c) (((c) & ~127) + (((c) & 1) * 4 + ((c) >> 2 & 1) * 2 + ((c) >> 1 & 1)) * 16 + ((c) >> 6 & 1) * 8 + ((c) >> 3 & 7))      /* so that `act` finds the 4 bytes of a lane in 4 vectors */" + c[j:]
i = c.index("#define DROW(i)"); j = c.index("// one token", i) if "// one token" in c[i:] else None
e = c.index("\n}\n", c.index("SG kernel void down(")) + 3
c = c[:i] + r'''#define ZROW 1216
SG kernel void act(global const half *ZE, global char *ZI) {
  int k = get_group_id(0) + get_group_id(1) * 8; half8 x[9]; half h_ = 2e-3h; global char *d = ZI + k * ZROW; for (int c = 0; c < 9; c++) x[c] = RH8(ZE + k * I + c * 128); for (int c = 0; c < 9; c++) { half8 y = fabs(x[c]); half4 z = fmax(y.lo, y.hi); z.lo = fmax(z.lo, z.hi); h_ = fmax(h_, fmax(z.s0, z.s1)); } float b = h_;
  b /= 127; half q = 127 / h_ * .9995f; intel_sub_group_block_write((global uint *)(d + I), as_uint(b)); for (int c = 0; c < 9; c++) { half8 y = rint(x[c] * (half8)q); intel_sub_group_block_write2((global uint *)(d + c * 128), (uint2)(as_uint(convert_char4(y.lo)), as_uint(convert_char4(y.hi)))); }
}
// rows h.. h + R - 1 of a piece's 8, N pairs, the inputs of FD pairs requested at once
#define XD(j) intel_sub_group_block_read2((global const uint *)(ZI + pr[j] * ZROW + c * 128))
#define ADDD(R, A, B) { uint2 x[B - A]; for (int j = A; j < B; j++) x[j - A] = XD(j); for (int j = A; j < B; j++) { for (int i = 0; i < R / 2; i++) { DOT(a[2 * i][j], w[i].s0, x[j - A].s0) DOT(a[2 * i + 1][j], w[i].s1, x[j - A].s0) } for (int i = 0; i < R / 2; i++) { DOT(a[2 * i][j], u[i].s0, x[j - A].s1) DOT(a[2 * i + 1][j], u[i].s1, x[j - A].s1) } } }
#define DOWNI(N, R, h, PAIRS) { int a[R][N], pr[N]; for (int j = 0; j < N; j++) { pr[j] = PAIR(j); for (int i = 0; i < R; i++) a[i][j] = 0; } \
  LOOP for (int c = 0; c < 9; c++) { uint2 u[R / 2], w[R / 2]; for (int i = 0; i < R / 2; i++) u[i] = intel_sub_group_block_read2((global const uint *)(W + c * 512 + (h / 2 + i) * 128)); for (int i = 0; i < R / 2; i++) { w[i] = u[i] << 4 & 0xF0F0F0F0; u[i] &= 0xF0F0F0F0; } PAIRS } \
  for (int j = 0; j < N; j++) { float z = as_float(intel_sub_group_block_read((global const uint *)(ZI + pr[j] * ZROW + I))); for (int i = 0; i < R; i++) { float v = sub_group_reduce_add(convert_float(a[i][j]) * z) * convert_float(sc[r + h + i]); if (!L) YE[pr[j] * H + r + h + i] = v; } } }
SG kernel void down(global const uchar *EW, global const half *ES, global const char *ZI, global float *YE, global int *P) {
  int ne = P[0]; for (;;) { NEXT(2, H / 8, 2654208) int r = at * 8; global const half *sc = ES + q[0] * 2 * H + H;
    for (int k = 0; k < q[2]; k += 8) { int n = min(8, q[2] - k); if (n == 1) DOWNI(1, 8, 0, ADDD(8, 0, 1)) else if (n == 2) DOWNI(2, 8, 0, ADDD(8, 0, 2)) else if (n <= 4) { DOWNI(4, 4, 0, ADDD(4, 0, 4)) DOWNI(4, 4, 4, ADDD(4, 0, 4)) } else { DOWNI(8, 4, 0, ADDD(4, 0, 4) ADDD(4, 4, 8)) DOWNI(8, 4, 4, ADDD(4, 0, 4) ADDD(4, 4, 8)) } } }
}
#ifdef BIG
SG kernel void downm(global const uchar *EW, global const half *ES, global const char *ZI, global float *YE, global int *P) {
  int ne = P[0]; for (;;) { NEXT(2, H / 8, 2654208) int r = at * 8; global const half *sc = ES + q[0] * 2 * H + H;
    for (int k = 0; k < q[2]; k += 8) { int n = min(8, q[2] - k); if (n <= 2) DOWNI(2, 8, 0, ADDD(8, 0, 2)) else if (n <= 4) DOWNI(4, 8, 0, ADDD(8, 0, 4)) else DOWNI(8, 8, 0, ADDD(8, 0, 8)) } }
}
#endif
''' + c[e:]
c = c.replace("DOWN8(1) }", "DOWNI(1, 8, 0, ADDD(8, 0, 1)) }"); F["gpu.cl"] = c
i = c.index("SG kernel void down1("); assert "global const half *ZE" in c[i:i + 200]; F["gpu.cl"] = c = c[:i] + c[i:].replace("global const half *ZE", "global const char *ZI", 1)
py("XI = D(3, MT, 2496, t=np.int8); ", "XI = D(3, MT, 2496, t=np.int8); ZI = D(MT * 8, 1216, t=np.int8); ")
py('add("down1", (EV, ES, ZE, YE, P)', 'add("act", (ZE, ZI), 8 * 16, 1, 16, lo=1, hi=1); add("down1", (EV, ES, ZI, YE, P)')
py('s.L.g_use(s.main); add("down", (W, ES, ZE, YE, P), 1024 * 16, 0, 16, 1, 0, a, b)', 'add("act", (ZE, ZI), 8 * 16, 1, 16, lo=a, hi=b); add("down" if a < 9 else "downm", (W, ES, ZI, YE, P), (1024 if a < 9 else 512) * 16, 0, 16, 1, 0, a, b); s.L.g_use(s.main)')
g = F["gpu.py"]; i = g.index("for W, a, b in ((EV, 2, 8)"); j = g.index("\n", i)
