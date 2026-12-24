# more than 8 tokens: 8 weight rows per read of the inputs. One nibble position of 8 x 32 columns is unpacked at a time (16 registers), so 8 x N sums fit
cl("// Experts. Threads claim the next piece", r'''#define NIB2(w) (as_half2((ushort2)(((w) & (ushort2)0x3C0) ^ (ushort2)0x4E00)) - (half2)24)
#define SHIFT(w, n) (n == 0 ? (w) << (ushort2)6 : n == 1 ? (w) << (ushort2)2 : n == 2 ? (w) >> (ushort2)2 : (w) >> (ushort2)6)
#define RW2(p) intel_sub_group_block_read_us2((global const ushort *)(p))
#define RH2(p) as_half2(intel_sub_group_block_read_us2((global const ushort *)(p)))
#define STEP(N, n, z) for (int i = 0; i < 8; i++) w[i] = NIB2(SHIFT(u[i], n)); for (int j = 0; j < N; j++) x[j] = RH2(z); for (int j = 0; j < N; j++) for (int i = 0; i < 8; i++) a[i][j] = fma(w[i].s1, x[j].s1, fma(w[i].s0, x[j].s0, a[i][j]));
// 8 rows of two pieces next to each other
#define UPW(N) { half a[8][N]; int pr[N]; for (int j = 0; j < N; j++) { pr[j] = PAIR(j); for (int i = 0; i < 8; i++) a[i][j] = 0; } \
  LOOP for (int c = 0; c < 18; c++) { int o = (c >> 1) * 512 + (c & 1) * 64, q_ = (c >> 1) * 256 + (c & 1) * 32; ushort2 u[8]; half2 w[8], x[N]; for (int i = 0; i < 8; i++) u[i] = RW2(W + o + (i >> 2) * PIECE + (i & 3) * 128); \
    STEP(N, 0, XE + (pr[j] >> 3) * H + q_) STEP(N, 1, XE + (pr[j] >> 3) * H + q_ + 64) STEP(N, 2, XE + (pr[j] >> 3) * H + q_ + 128) STEP(N, 3, XE + (pr[j] >> 3) * H + q_ + 192) } \
  for (int j = 0; j < N; j++) for (int i = 0; i < 4; i++) { int m = (i >> 1) * 4 + (i & 1); float ga = TOTAL(a[m][j]) * 16 * convert_float(sc[r + i]), up = TOTAL(a[m + 2][j]) * 16 * convert_float(sc[r + i + I]); int c = r + i; \
    if (!L) ZE[pr[j] * I + (c & ~127) + (c & 3) * 32 + ((c >> 6) & 1) * 16 + ((c & 63) >> 2)] = convert_half(th(ga * .25f) * 4 / (1 + native_exp(-ga)) * th(up * .04f) * 25 / XS); } }
#define DOWNW(N) { half a[8][N]; int pr[N]; for (int j = 0; j < N; j++) { pr[j] = PAIR(j); for (int i = 0; i < 8; i++) a[i][j] = 0; } \
  LOOP for (int c = 0; c < 9; c++) { ushort2 u[8]; half2 w[8], x[N]; for (int i = 0; i < 8; i++) u[i] = RW2(W + c * 512 + i * 64); \
    STEP(N, 0, ZE + pr[j] * I + c * 128) STEP(N, 1, ZE + pr[j] * I + c * 128 + 32) STEP(N, 2, ZE + pr[j] * I + c * 128 + 64) STEP(N, 3, ZE + pr[j] * I + c * 128 + 96) } \
  for (int j = 0; j < N; j++) for (int i = 0; i < 8; i++) { float v = TOTAL(a[i][j]) * 16 * convert_float(sc[r + i]); if (!L) YE[pr[j] * H + r + i] = v; } }
// Experts. Threads claim the next piece''')
cl("#define DROW(i)", f'''SG kernel void upm(global const uchar *EW, global const half *ES, global const half *XE, global half *ZE, global int *P) {{
  int ne = P[0]; for (;;) {{ int c = claim(P + 1), e = c / (I / 4), at = c % (I / 4) * 2; if (e >= ne) return; int q[3] = {{P[8 + 3 * e], P[9 + 3 * e], P[10 + 3 * e]}}; global const uchar *W = EW + (long)q[0] * EXPERT + at * PIECE; int r = at * 2; global const half *sc = ES + q[0] * 2 * H;
    for (int k = 0; k < q[2]; k += {NU}) {{ int n = min({NU}, q[2] - k); if (n <= 2) UPW(2) else if (n <= 4) UPW(4) else UPW({NU}) }} }}
}}
#define DROW(i)''')
cl("SG kernel void down(global const uchar *EW, global const half *ES, global const half *ZE, global float *YE, global int *P) {", f'''SG kernel void downm(global const uchar *EW, global const half *ES, global const half *ZE, global float *YE, global int *P) {{
  int ne = P[0]; for (;;) {{ NEXT(2, H / 8, 2654208) int r = at * 8; global const half *sc = ES + q[0] * 2 * H + H;
    for (int k = 0; k < q[2]; k += {ND}) {{ int n = min({ND}, q[2] - k); if (n <= 2) DOWNW(2) else if (n <= 4) DOWNW(4) else DOWNW({ND}) }} }}
}}
SG kernel void down(global const uchar *EW, global const half *ES, global const half *ZE, global float *YE, global int *P) {{''')
