import re
c = F["gpu.cl"]
def cut(a, b, new, at=0):
    global c
    i = c.index(a, at); j = c.index(b, i); c = c[:i] + new + c[j:]
# ---- the shared core
core = r'''// ---- INT4 weights times 8-bit inputs, with the GPU's 4-way integer dot product. Sums are exact, so the order of additions and the batch size cannot matter.
// Weights come in blocks of 128 bytes per row (256 columns; 2 x 16 32-bit lanes). What limits these kernels is waiting for memory, so each asks for the weights of a step
// and for as many tokens' inputs as registers allow in one go, and only then calculates
int __builtin_IB_dp4a_ss(int c, int a, int b) __attribute__((const));
#define DOT(s, a, b) s = __builtin_IB_dp4a_ss(s, as_int(a), as_int(b));      /* s + the 4 products of bytes */
#define RU2(p) intel_sub_group_block_read2((global const uint *)(p))
#define RU4(p) intel_sub_group_block_read4((global const uint *)(p))
#define UNPACK(R) for (int i = 0; i < R; i++) { w[i] = u[i] << 4 & 0xF0F0F0F0; u[i] &= 0xF0F0F0F0; }      /* low and high nibbles as bytes, times 16 */
#define DOTS(R, A, B) for (int j = A; j < B; j++) { for (int i = 0; i < R; i++) DOT(a[i][j], w[i].s0, x[j - A].s0) for (int i = 0; i < R; i++) DOT(a[i][j], w[i].s1, x[j - A].s1) for (int i = 0; i < R; i++) DOT(a[i][j], u[i].s0, x[j - A].s2) for (int i = 0; i < R; i++) DOT(a[i][j], u[i].s1, x[j - A].s3) }
#define ALSO(R, X, A, B) { uint4 x[B - A]; for (int j = A; j < B; j++) x[j - A] = X(j); DOTS(R, A, B) }
// a[i][j] += rows h.. h + R - 1, blocks c0.. c1 - 1, times the inputs X(j) of the first N0 tokens; MORE: ALSO() for the others
#define TIMES(R, h, c0, c1, X, N0, MORE) LOOP for (int c = c0; c < c1; c++) { uint2 u[R], w[R]; for (int i = 0; i < R; i++) u[i] = RU2(W + c * 512 + (h + i) * 128); uint4 x[N0]; for (int j = 0; j < N0; j++) x[j] = X(j); UNPACK(R) DOTS(R, 0, N0) MORE }
#define ZERO(R, N) for (int i = 0; i < R; i++) for (int j = 0; j < N; j++) a[i][j] = 0;
'''
i = c.index("int __builtin_IB_dp4a_ss"); j = c.index("\n", c.index("#define DOT(", i)) + 1; c = c[:i] + c[j:]
# ---- attention rows
rows = r'''// query, gate, distance, key and value rows
#define IN4 int row = g * 4; global const uchar *W = W0 + (long)g * 4992; global const half *sc = (global const half *)(W + 4 * I); global const char *x0 = X + (multi && row >= R_K ? (row >= R_V ? 2 : 1) * MT * XIROW : 0);
#define XR(j) RU4(x0 + (t + j) * XIROW + c * 256)
// Y [t][ROWS] = X W' for R of the 4 rows and N tokens: integer sums over the 48 columns of a scale, then fp32
#define ROWS8(N, R, h, N0, MORE) { float f[R][N]; for (int i = 0; i < R; i++) for (int j = 0; j < N; j++) f[i][j] = 0; \
  LOOP for (int m = 0; m < 3; m++) { int a[R][N]; ZERO(R, N) TIMES(R, h, m * 3, m * 3 + 3, XR, N0, MORE) \
    float z[R]; for (int i = 0; i < R; i++) z[i] = convert_float(RH1(sc + (h + i) * 48 + m * 16)) / 16; for (int j = 0; j < N; j++) { float y = RF1(x0 + (t + j) * XIROW + H + m * 64); for (int i = 0; i < R; i++) f[i][j] += convert_float(a[i][j]) * (z[i] * y); } } \
  for (int j = 0; j < N; j++) for (int i = 0; i < R; i++) { float v = sub_group_reduce_add(f[i][j]); if (!L) Y[(t + j) * ROWS + row + h + i] = v; } }
#define ROWS4A global const uchar *W0, global const char *X, global float *Y, global const int *U, int multi
#ifdef BIG
SG kernel void rows4m(ROWS4A) { MANY IN4 if (left <= 4) ROWS8(4, 4, 0, 4, ) else ROWS8(8, 4, 0, RM0, ALSO(4, XR, RM0, 8)) }
#else
#define ONE int g = get_group_id(0), t = 0; IN4
SG kernel void rows4_1(ROWS4A) { ONE ROWS8(1, 4, 0, 1, ) }
SG kernel void rows4_2(ROWS4A) { ONE ROWS8(2, 4, 0, 2, ) }
SG kernel void rows4_3(ROWS4A) { ONE ROWS8(3, 4, 0, 2, ALSO(4, XR, 2, 3)) }
SG kernel void rows4_4(ROWS4A) { ONE ROWS8(4, 4, 0, 2, ALSO(4, XR, 2, 4)) }
SG kernel void rows4_6(ROWS4A) { ONE ROWS8(6, 2, 0, 3, ALSO(2, XR, 3, 6)) ROWS8(6, 2, 2, 3, ALSO(2, XR, 3, 6)) }
SG kernel void rows4_8(ROWS4A) { ONE ROWS8(8, 2, 0, 4, ALSO(2, XR, 4, 8)) ROWS8(8, 2, 2, 4, ALSO(2, XR, 4, 8)) }
#endif
'''
i = c.index("#define IN4 int row"); i0 = c.rfind("// query, gate, distance, key and value rows", 0, i); j = c.index("#endif\n", c.index("SG kernel void rows4m(", i)) + 7
c = c[:i0] + core + rows + "#ifndef BIG\n" + c[j:]
# ---- experts
i = c.index("#define X4(j)"); j = c.index("#define ZAT(c)", i); c = c[:i] + "#define ACT(ga, up) convert_half(th(ga * .25f) * 4 / (1 + native_exp(-ga)) * th(up * .04f) * 25 / XS)\n" + c[j:]
i = c.index("#define PR(N)"); j = c.index("// Experts. Threads claim the next piece", i)
c = c[:i] + r'''#define XU(j) RU4(XE + (pr[j] >> 3) * XEROW + c * 256)
// the piece's 4 rows (2 gate, 2 up) for N pairs, and the activation
#define UPN(N, N0, MORE) { int a[4][N], pr[N]; for (int j = 0; j < N; j++) pr[j] = PAIR(j); ZERO(4, N) TIMES(4, 0, 0, 9, XU, N0, MORE) \
  for (int j = 0; j < N; j++) { float z = RF1(XE + (pr[j] >> 3) * XEROW + H) / 16; for (int i = 0; i < 2; i++) { float ga = sub_group_reduce_add(convert_float(a[i][j]) * z) * convert_float(sc[r + i]), up = sub_group_reduce_add(convert_float(a[2 + i][j]) * z) * convert_float(sc[r + i + I]); if (!L) ZE[pr[j] * I + ZAT(r + i)] = ACT(ga, up); } } }
''' + c[j:]
i = c.index("// first matrices (gate and up"); j = c.index("#define ZROW 1216", i)
c = c[:i] + r'''// Batches of more than 8 tokens use a second program (BIG) with half the threads and twice the registers: all inputs of a pass are on their way at once
#ifdef BIG
#define EACH(k1, k2, k4, k8) for (int k = 0; k < q[2]; k += 8) { int n = q[2] - k; if (n == 1) k1 else if (n == 2) k2 else if (n <= 4) k4 else k8 }
SG kernel void upm(global const uchar *EW, global const half *ES, global const char *XE, global half *ZE, global int *P) {
  int ne = P[0]; for (;;) { NEXT(1, I / 2, 0) int r = at * 2; global const half *sc = ES + q[0] * 2 * H; EACH(UPN(1, 1, ), UPN(2, 2, ), UPN(4, 4, ), UPN(8, 8, )) }
}
#else
#define EACH(k1, k2, k4, k8) { int k = 0, n = q[2]; if (n == 1) k1 else if (n == 2) k2 else if (n <= 4) k4 else k8 }      /* at most 8 tokens, and a token takes an expert once */
SG kernel void up(global const uchar *EW, global const half *ES, global const char *XE, global half *ZE, global int *P) {
  int ne = P[0]; for (;;) { NEXT(1, I / 2, 0) int r = at * 2; global const half *sc = ES + q[0] * 2 * H; EACH(UPN(1, 1, ), UPN(2, 2, ), UPN(4, 3, ALSO(4, XU, 3, 4)), UPN(8, 3, ALSO(4, XU, 3, 6) ALSO(4, XU, 6, 8))) }
}
#endif
''' + c[j:]
i = c.index("SG kernel void act("); j = c.index("// The same for a single token", i); act = c[i:c.index("\n}\n", i) + 3]
c = c[:i] + "#ifndef BIG\n// activations -> 8-bit inputs of `down`, with a scale per lane (72 columns)\n" + act + "#endif\n" + r'''// rows h.. h + R - 1 of a piece's 8 for N pairs; a row's 128 columns are half a block
#define XD(j) RU2(ZI + pr[j] * ZROW + c * 128)
#define DOTD(R, A, B) for (int j = A; j < B; j++) { for (int i = 0; i < R / 2; i++) { DOT(a[2 * i][j], w[i].s0, x[j - A].s0) DOT(a[2 * i + 1][j], w[i].s1, x[j - A].s0) } for (int i = 0; i < R / 2; i++) { DOT(a[2 * i][j], u[i].s0, x[j - A].s1) DOT(a[2 * i + 1][j], u[i].s1, x[j - A].s1) } }
#define ALSOD(R, A, B) { uint2 x[B - A]; for (int j = A; j < B; j++) x[j - A] = XD(j); DOTD(R, A, B) }
#define DOWNN(N, R, h, N0, MORE) { int a[R][N], pr[N]; for (int j = 0; j < N; j++) pr[j] = PAIR(j); ZERO(R, N) \
  LOOP for (int c = 0; c < 9; c++) { uint2 u[R / 2], w[R / 2]; for (int i = 0; i < R / 2; i++) u[i] = RU2(W + c * 512 + (h / 2 + i) * 128); uint2 x[N0]; for (int j = 0; j < N0; j++) x[j] = XD(j); UNPACK(R / 2) DOTD(R, 0, N0) MORE } \
  for (int j = 0; j < N; j++) { float z = RF1(ZI + pr[j] * ZROW + I); for (int i = 0; i < R; i++) { float v = sub_group_reduce_add(convert_float(a[i][j]) * z) * convert_float(sc[r + h + i]); if (!L) YE[pr[j] * H + r + h + i] = v; } } }
#ifdef BIG
SG kernel void downm(global const uchar *EW, global const half *ES, global const char *ZI, global float *YE, global int *P) {
  int ne = P[0]; for (;;) { NEXT(2, H / 8, 2654208) int r = at * 8; global const half *sc = ES + q[0] * 2 * H + H; EACH(DOWNN(1, 8, 0, 1, ), DOWNN(2, 8, 0, 2, ), DOWNN(4, 8, 0, 4, ), DOWNN(8, 8, 0, DM0, ALSOD(8, DM0, 8))) }
}
#else
SG kernel void down(global const uchar *EW, global const half *ES, global const char *ZI, global float *YE, global int *P) {
  int ne = P[0]; for (;;) { NEXT(2, H / 8, 2654208) int r = at * 8; global const half *sc = ES + q[0] * 2 * H + H;
    EACH(DOWNN(1, 8, 0, 1, ), DOWNN(2, 8, 0, 2, ), { DOWNN(4, 4, 0, 4, ) DOWNN(4, 4, 4, 4, ) }, { DOWNN(8, 4, 0, 4, ALSOD(4, 4, 8)) DOWNN(8, 4, 4, 4, ALSOD(4, 4, 8)) }) }
}
''' + c[j:]
c = c.replace("UPN(1) }\n", "UPN(1, 1, ) }\n").replace("DOWNI(1, 8, 0, ADDD(8, 0, 1)) }", "DOWNN(1, 8, 0, 1, ) }")
c = c.rstrip("\n") + "\n#endif\n"
# everything the big program does not need
i = c.index("// Loop gates: x <-"); c = c[:i] + "#ifndef BIG\n" + c[i:]
i = c.index("#define NIBZ(w, z)") ; i = c.rfind("\n", 0, c.rfind("// Y [t][step]", 0, i)) + 1; c = c[:i] + "#endif\n" + c[i:]
i = c.index("// (token, choice) pairs grouped by expert")
j = c.index("inline int claim("); c = c[:j] + "#endif\n" + c[j:]
c = c.replace("#define XIROW 2496\n", "").replace("#define XEROW 2368\n", ""); i = c.index("#define XS 16.f"); c = c[:i] + "#define XIROW 2496                                /* bytes per token of 8-bit inputs with their scales: attention rows, experts, experts' second matrix */\n#define XEROW 2368\n" + c[i:]
F["gpu.cl"] = c; O = O.replace("-DFL=3", "")
F["gpu.py"] = F["gpu.py"].replace("s.o.replace('-DFL=3', '-DFL=8') + ' -DBIG", "s.o + ' -DBIG")
opts(f"-DRM0={RM0} -DDM0={DM0}")
g = F["gpu.py"]; i = g.index("for W, a, b in ((EV, 2, 8), (s.EW[l], 9, MT)):"); j = g.index("\n", i)
F["gpu.py"] = g[:i] + '''for W, a, b, th, up, down, use in ((EV, 2, 8, 1024, "up", "down", s.main), (s.EW[l], 9, MT, 512, "upm", "downm", s.big)):
                s.L.g_use(use); add(up, (W, ES, XE, ZE, P), th * 16, 0, 16, 1, v < 47, a, b); s.L.g_use(s.main); add("act", (ZE, ZI), 8 * 16, 1, 16, lo=a, hi=b); s.L.g_use(use); add(down, (W, ES, ZI, YE, P), th * 16, 0, 16, lo=a, hi=b); s.L.g_use(s.main)''' + g[j:]
