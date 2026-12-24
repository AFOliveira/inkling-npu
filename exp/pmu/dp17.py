# inputs: per block of 256 columns first the 32 dwords of vector 0 (low nibbles, high nibbles), then those of vector 1
cl("(s & 1) * 64 + (l & 1) * 128 + (l >> 2) * 2", "(s & 1) * 128 + (l & 1) * 64 + (l >> 2) * 2")
c = F["gpu.cl"]; i = c.index("#define UPN(N) {"); j = c.index("// Experts. Threads claim the next piece", i)
F["gpu.cl"] = c[:i] + r'''// a[i][j] = rows h.. h + R - 1 of a piece times the inputs of pair j (AT(j): where they are). Weights are unpacked a quarter at a time, to have registers for the sums
#define QUARTERS(N, R, v) { uint w[R]; for (int i = 0; i < R; i++) { w[i] = u[i].s##v << 4 & 0xF0F0F0F0; u[i].s##v &= 0xF0F0F0F0; } \
    for (int j = 0; j < N; j++) { uint2 x = intel_sub_group_block_read2((global const uint *)(XE + AT(j) + c * 256 + v * 128)); for (int i = 0; i < R; i++) DOT(a[i][j], w[i], x.s0) for (int i = 0; i < R; i++) DOT(a[i][j], u[i].s##v, x.s1) } }
#define SUMS(N, R, h) for (int i = 0; i < R; i++) for (int j = 0; j < N; j++) a[i][j] = 0; \
    LOOP for (int c = 0; c < 9; c++) { uint2 u[R]; for (int i = 0; i < R; i++) u[i] = intel_sub_group_block_read2((global const uint *)(W + c * 512 + (h + i) * 128)); QUARTERS(N, R, 0) QUARTERS(N, R, 1) }
#define SCALE(j) as_float(intel_sub_group_block_read((global const uint *)(XE + AT(j) + H))) / 16
#define ACT(ga, up) convert_half(th(ga * .25f) * 4 / (1 + native_exp(-ga)) * th(up * .04f) * 25 / XS)
#define ZAT(c) (((c) & ~127) + ((c) & 3) * 32 + (((c) >> 6) & 1) * 16 + (((c) & 63) >> 2))
#define UPN(N) { int a[4][N], pr[N]; for (int j = 0; j < N; j++) pr[j] = PAIR(j); SUMS(N, 4, 0) \
  for (int j = 0; j < N; j++) { float z = SCALE(j); for (int i = 0; i < 2; i++) { float ga = sub_group_reduce_add(convert_float(a[i][j]) * z) * convert_float(sc[r + i]), up = sub_group_reduce_add(convert_float(a[2 + i][j]) * z) * convert_float(sc[r + i + I]); if (!L) ZE[pr[j] * I + ZAT(r + i)] = ACT(ga, up); } } }
#define AT(j) (AT_)
// 9 to 16 pairs: the 4 rows in two halves, to have registers for the sums; so the weights are still read once. Lane j holds pair j's results: one activation for all
#define HALF(N, h) { int a[2][N]; SUMS(N, 2, h) for (int j = 0; j < N; j++) { float z = SCALE(j); for (int i = 0; i < 2; i++) { float v = sub_group_reduce_add(convert_float(a[i][j]) * z); if (L == j) o[h + i] = v; } } }
#define UPN2(N) { int pv = P[400 + q[1] + k + min((int)L, q[2] - k - 1)], av = (pv >> 3) * XEROW; float o[4]; HALF(N, 0) HALF(N, 2) \
  for (int i = 0; i < 2; i++) { float ga = o[i] * convert_float(sc[r + i]), up = o[2 + i] * convert_float(sc[r + i + I]); if ((int)L < min(N, q[2] - k)) ZE[pv * I + ZAT(r + i)] = ACT(ga, up); } }
'''.replace("#define AT(j) (AT_)\n", "").replace("AT(j)", "AT(j)") + c[j:]
# where pair j's inputs are: scalars up to 8 pairs, lanes of a vector above
c = F["gpu.cl"]; a, b = c.index("#define UPN(N) {"), c.index("#define UPN2(N) {"); 
F["gpu.cl"] = c.replace("#define QUARTERS(N, R, v)", "#define QUARTERS(N, R, v, AT)").replace("#define SUMS(N, R, h)", "#define SUMS(N, R, h, AT)").replace("QUARTERS(N, R, 0) QUARTERS(N, R, 1)", "QUARTERS(N, R, 0, AT) QUARTERS(N, R, 1, AT)").replace("#define SCALE(j)", "#define SCALE(j, AT)").replace("SUMS(N, 4, 0)", "SUMS(N, 4, 0, AT1)").replace("SUMS(N, 2, h)", "SUMS(N, 2, h, AT2)").replace("int a[4][N], pr[N]; for (int j = 0; j < N; j++) pr[j] = PAIR(j);", "int a[4][N], pr[N]; for (int j = 0; j < N; j++) pr[j] = PAIR(j);").replace("{ float z = SCALE(j); for (int i = 0; i < 2; i++) { float ga", "{ float z = SCALE(j, AT1); for (int i = 0; i < 2; i++) { float ga").replace("{ float z = SCALE(j); for (int i = 0; i < 2; i++) { float v", "{ float z = SCALE(j, AT2); for (int i = 0; i < 2; i++) { float v").replace("// a[i][j] = rows h..", "#define AT1(j) (pr[j] >> 3) * XEROW\n#define AT2(j) sub_group_broadcast(av, j)\n// a[i][j] = rows h..")
if K != "8": cl("k += 8) { int n = min(8, q[2] - k); if (n == 1) UPN(1) else if (n == 2) UPN(2) else if (n <= 4) UPN(4) else UPN(8) }", "k += 16) { int n = min(16, q[2] - k); if (n == 1) UPN(1) else if (n == 2) UPN(2) else if (n <= 4) UPN(4) else if (n <= 8) UPN(8) else " + ("if (n <= 12) UPN2(12) else " if K else "") + "UPN2(16) }")
