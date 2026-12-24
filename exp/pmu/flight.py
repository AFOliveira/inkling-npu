# from d_1: rows R at a time, the inputs of FL pairs requested at once
c = F["gpu.cl"]; i = c.index("#define UPN(N) {"); j = c.index("// Experts. Threads claim the next piece", i)
F["gpu.cl"] = c[:i] + r'''#define X4(j) intel_sub_group_block_read4((global const uint *)(XE + (pr[j] >> 3) * XEROW + c * 256))
#define ADDP(N, R, A, B) { uint4 x[B - A]; for (int j = A; j < B && j < N; j++) x[j - A] = X4(j); for (int j = A; j < B && j < N; j++) { for (int i = 0; i < R; i++) DOT(a[i][j], w[i].s0, x[j - A].s0) for (int i = 0; i < R; i++) DOT(a[i][j], w[i].s1, x[j - A].s1) for (int i = 0; i < R; i++) DOT(a[i][j], u[i].s0, x[j - A].s2) for (int i = 0; i < R; i++) DOT(a[i][j], u[i].s1, x[j - A].s3) } }
#define SUMS(N, R, h, MORE) for (int i = 0; i < R; i++) for (int j = 0; j < N; j++) a[i][j] = 0; \
    LOOP for (int c = 0; c < 9; c++) { uint2 u[R], w[R]; for (int i = 0; i < R; i++) u[i] = intel_sub_group_block_read2((global const uint *)(W + c * 512 + (h + i) * 128)); \
      uint4 x[FL]; for (int j = 0; j < FL && j < N; j++) x[j] = X4(j); for (int i = 0; i < R; i++) { w[i] = u[i] << 4 & 0xF0F0F0F0; u[i] &= 0xF0F0F0F0; } \
      for (int j = 0; j < FL && j < N; j++) { for (int i = 0; i < R; i++) DOT(a[i][j], w[i].s0, x[j].s0) for (int i = 0; i < R; i++) DOT(a[i][j], w[i].s1, x[j].s1) for (int i = 0; i < R; i++) DOT(a[i][j], u[i].s0, x[j].s2) for (int i = 0; i < R; i++) DOT(a[i][j], u[i].s1, x[j].s3) } MORE }
#define SCALE(j) as_float(intel_sub_group_block_read((global const uint *)(XE + (pr[j] >> 3) * XEROW + H))) / 16
#define ACT(ga, up) convert_half(th(ga * .25f) * 4 / (1 + native_exp(-ga)) * th(up * .04f) * 25 / XS)
#define ZAT(c) (((c) & ~127) + ((c) & 3) * 32 + (((c) >> 6) & 1) * 16 + (((c) & 63) >> 2))
#define PR(N) int pr[N]; for (int j = 0; j < N; j++) pr[j] = PAIR(j);
#define UP4(N, MORE) { PR(N) int a[4][N]; SUMS(N, 4, 0, MORE) \
  for (int j = 0; j < N; j++) { float z = SCALE(j); for (int i = 0; i < 2; i++) { float ga = sub_group_reduce_add(convert_float(a[i][j]) * z) * convert_float(sc[r + i]), up = sub_group_reduce_add(convert_float(a[2 + i][j]) * z) * convert_float(sc[r + i + I]); if (!L) ZE[pr[j] * I + ZAT(r + i)] = ACT(ga, up); } } }
#define HALF(N, h, MORE) { int a[2][N]; SUMS(N, 2, h, MORE) for (int j = 0; j < N; j++) { float z = SCALE(j); for (int i = 0; i < 2; i++) { float v = sub_group_reduce_add(convert_float(a[i][j]) * z); if (L == j) o[h + i] = v; } } }
#define UP2(N, MORE) { PR(N) float o[4]; HALF(N, 0, MORE) HALF(N, 2, MORE) int pv = P[400 + q[1] + k + min((int)L, q[2] - k - 1)]; \
  for (int i = 0; i < 2; i++) { float ga = o[i] * convert_float(sc[r + i]), up = o[2 + i] * convert_float(sc[r + i + I]); if ((int)L < min(N, q[2] - k)) ZE[pv * I + ZAT(r + i)] = ACT(ga, up); } }
#define UPN(N) UP4(N, )
''' + c[j:]
def cases(v):
    F["gpu.cl"] = F["gpu.cl"].replace("k += 8) { int n = min(8, q[2] - k); if (n == 1) UPN(1) else if (n == 2) UPN(2) else if (n <= 4) UPN(4) else UPN(8) }", v, 1); assert v in F["gpu.cl"]
S8, S4 = "k += 8) { int n = min(8, q[2] - k); ", "if (n == 1) UP4(1, ) else if (n == 2) UP4(2, ) else if (n <= 4) UP4(4, ) else "
if K == "h8": opts("-DFL=8"); cases(S8 + S4 + "UP2(8, ) }")
if K == "h6": opts("-DFL=6"); cases(S8.replace("8", "6") + S4 + "UP2(6, ) }")
if K == "r3": opts("-DFL=3"); cases(S8 + S4.replace("UP4(4, )", "UP4(4, ADDP(4, 4, 3, 4))") + "UP4(8, ADDP(8, 4, 3, 6) ADDP(8, 4, 6, 8)) }")
if K == "g8": opts("-DFL=8 -cl-intel-256-GRF-per-thread"); cases(S8 + S4 + "UP4(8, ) }")
if K == "g16": opts("-DFL=8 -cl-intel-256-GRF-per-thread"); cases(S8.replace("8", "16") + S4 + "if (n <= 8) UP4(8, ) else UP2(16, ADDP(16, 2, 8, 16)) }")
