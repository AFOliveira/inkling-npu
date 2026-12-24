c = F["gpu.cl"]; i = c.index("#define UPN(N) {"); j = c.index("// Experts. Threads claim the next piece", i)
F["gpu.cl"] = c[:i] + r'''// Rows h.. h + R - 1 of a piece times the inputs of N pairs; the result for pair j goes to lane j of out[i], so that the activation is computed once for all pairs
#define SUMS(N, R, h, out) { int a[R][N]; for (int i = 0; i < R; i++) for (int j = 0; j < N; j++) a[i][j] = 0; \
    LOOP for (int c = 0; c < 9; c++) { uint2 u[R], w[R]; for (int i = 0; i < R; i++) u[i] = intel_sub_group_block_read2((global const uint *)(W + c * 512 + (h + i) * 128)); for (int i = 0; i < R; i++) { w[i] = u[i] << 4 & 0xF0F0F0F0; u[i] &= 0xF0F0F0F0; } \
      for (int j = 0; j < N; j++) { uint4 x = intel_sub_group_block_read4((global const uint *)(XE + sub_group_broadcast(at_, j) + c * 256)); for (int i = 0; i < R; i++) DOT(a[i][j], w[i].s0, x.s0) for (int i = 0; i < R; i++) DOT(a[i][j], w[i].s1, x.s1) for (int i = 0; i < R; i++) DOT(a[i][j], u[i].s0, x.s2) for (int i = 0; i < R; i++) DOT(a[i][j], u[i].s1, x.s3) } } \
    for (int j = 0; j < N; j++) { float z = as_float(intel_sub_group_block_read((global const uint *)(XE + sub_group_broadcast(at_, j) + H))) / 16; for (int i = 0; i < R; i++) { float v = sub_group_reduce_add(convert_float(a[i][j]) * z); if (L == j) out[h + i] = v; } } }
#define PAIRS(N) int pr = P[400 + q[1] + k + min((int)L, q[2] - k - 1)], at_ = (pr >> 3) * XEROW; float o[4];
#define ENDS(N) for (int i = 0; i < 2; i++) { float ga = o[i] * convert_float(sc[r + i]), up = o[2 + i] * convert_float(sc[r + i + I]); int c = r + i; ga = th(ga * .25f) * 4 / (1 + native_exp(-ga)) * th(up * .04f) * 25 / XS; if ((int)L < min(N, q[2] - k)) ZE[pr * I + (c & ~127) + (c & 3) * 32 + ((c >> 6) & 1) * 16 + ((c & 63) >> 2)] = convert_half(ga); }
#define UPN(N) { PAIRS(N) SUMS(N, 4, 0, o) ENDS(N) }
// 9 to 16 pairs: the piece's 4 rows in two halves, to have registers for the sums; so the weights are still read once
#define UPN2(N) { PAIRS(N) SUMS(N, 2, 0, o) SUMS(N, 2, 2, o) ENDS(N) }
''' + c[j:]
if K != "8": cl("k += 8) { int n = min(8, q[2] - k); if (n == 1) UPN(1) else if (n == 2) UPN(2) else if (n <= 4) UPN(4) else UPN(8) }", "k += 16) { int n = min(16, q[2] - k); if (n == 1) UPN(1) else if (n == 2) UPN(2) else if (n <= 4) UPN(4) else if (n <= 8) UPN(8) else " + ("if (n <= 12) UPN2(12) else " if K else "") + "UPN2(16) }")
