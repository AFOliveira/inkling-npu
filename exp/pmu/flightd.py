# `down`, 256 registers: R rows at a time, inputs of FD pairs requested at once
c = F["gpu.cl"]; i = c.index("SG kernel void down(")
F["gpu.cl"] = c[:i] + r'''#define DOWNX(N, R, h, FD) { half a[R][N]; int pr[N]; for (int j = 0; j < N; j++) { pr[j] = PAIR(j); for (int i = 0; i < R; i++) a[i][j] = 0; } \
  LOOP for (int c = 0; c < 9; c++) { ushort4 v[R / 2]; half8 w[R], x[FD]; for (int i = 0; i < R / 2; i++) v[i] = RW4(W + c * 512 + (h + i) * 128); for (int j = 0; j < FD; j++) x[j] = RH8(ZE + pr[j] * I + c * 128); \
    for (int i = 0; i < R / 2; i++) { DROW(i) w[2 * i] = s; w[2 * i + 1] = t; } for (int j = 0; j < FD; j++) for (int i = 0; i < R; i++) a[i][j] = chain(w[i], x[j], a[i][j]); \
    if (N > FD) { for (int j = FD; j < N; j++) x[j - FD] = RH8(ZE + pr[j] * I + c * 128); for (int j = FD; j < N; j++) for (int i = 0; i < R; i++) a[i][j] = chain(w[i], x[j - FD], a[i][j]); } } \
  for (int j = 0; j < N; j++) for (int i = 0; i < R; i++) { float v = TOTAL(a[i][j]) * 16 * convert_float(sc[r + 2 * h + i]); if (!L) YE[pr[j] * H + r + 2 * h + i] = v; } }
''' + c[i:]
o = "k += 8) { int n = min(8, q[2] - k); if (n == 1) DOWN8(1) else if (n == 2) DOWN8(2) else if (n <= 4) DOWN8(4) else DOWN4(8) }"
if K2 == "8": cl(o, o.replace("else DOWN4(8)", "else DOWNX(8, 8, 0, 8)").replace("DOWN8(4)", "DOWNX(4, 8, 0, 4)"))
if K2 == "16": cl(o, o.replace("8) {", "16) {", 1).replace("min(8", "min(16").replace("else DOWN4(8)", "else if (n <= 8) DOWNX(8, 8, 0, 8) else { DOWNX(16, 4, 0, 8) DOWNX(16, 4, 2, 8) }").replace("DOWN8(4)", "DOWNX(4, 8, 0, 4)"))
