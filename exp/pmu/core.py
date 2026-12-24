# new arithmetic for the experts: nibbles become halves by bit tricks, sums stay in fp16 along one fixed chain of fused multiply-adds, up to 8 pairs per pass over the weights
c = F["gpu.cl"]
cl("inline float sum8(float8 v)", '''// A 4-bit number becomes a half without a conversion (three moves on this GPU): its bits go to the top of the mantissa under the exponent of 16, which gives 16 + n
// for n = 0..15; the xor turns two's complement into n - 8 + 8. Weights are read as 16-bit words: word k, lane l, nibble j
#define NIB(w) (as_half4((ushort4)(((w) & (ushort4)0x3C0) ^ (ushort4)0x4E00)) - (half4)24)
#define LOW(w) (half8)(NIB((w) << (ushort4)6), NIB((w) << (ushort4)2))
#define HIGH(w) (half8)(NIB((w) >> (ushort4)2), NIB((w) >> (ushort4)6))
#define RW4(p) intel_sub_group_block_read_us4((global const ushort *)(p))
// Sums in fp16 are exact enough next to 4-bit weights, but only repeatable if every kernel adds in the same order: one chain through all columns
inline half chain(half8 a, half8 b, half s) { s = fma(a.s0, b.s0, s); s = fma(a.s1, b.s1, s); s = fma(a.s2, b.s2, s); s = fma(a.s3, b.s3, s); s = fma(a.s4, b.s4, s); s = fma(a.s5, b.s5, s); s = fma(a.s6, b.s6, s); return fma(a.s7, b.s7, s); }
#define TOTAL(a) sub_group_reduce_add(convert_float(a))
inline float sum8(float8 v)''')
c = F["gpu.cl"]; i = c.index("#define UPN(N) {"); j = c.index("// Experts. Threads claim", i)
UPN = r'''#define PAIR(j) P[400 + q[1] + k + min(j, q[2] - k - 1)]      /* past the last pair: the last again, which writes the same values */
#define UPN(N) { half a[4][N]; int pr[N]; for (int j = 0; j < N; j++) { pr[j] = PAIR(j); for (int i = 0; i < 4; i++) a[i][j] = 0; } \
  LOOP for (int c = 0; c < 9; c++) { ushort4 w[4]; half8 lo[4], hi[4]; for (int i = 0; i < 4; i++) w[i] = RW4(W + c * 512 + i * 128); for (int i = 0; i < 4; i++) { lo[i] = LOW(w[i]); hi[i] = HIGH(w[i]); } \
    for (int j = 0; j < N; j++) { global const half *z = XE + (pr[j] >> 3) * H + c * 256; half8 x = RH8(z), y = RH8(z + 128); for (int i = 0; i < 4; i++) a[i][j] = chain(lo[i], x, a[i][j]); for (int i = 0; i < 4; i++) a[i][j] = chain(hi[i], y, a[i][j]); } } \
  for (int j = 0; j < N; j++) for (int i = 0; i < 2; i++) { float ga = TOTAL(a[i][j]) * 16 * convert_float(sc[r + i]), up = TOTAL(a[2 + i][j]) * 16 * convert_float(sc[r + i + I]); int c = r + i; \
    if (!L) ZE[pr[j] * I + (c & ~127) + (c & 3) * 32 + ((c >> 6) & 1) * 16 + ((c & 63) >> 2)] = convert_half(th(ga * .25f) * 4 / (1 + native_exp(-ga)) * th(up * .04f) * 25 / XS); } }
'''
F["gpu.cl"] = c[:i] + UPN + c[j:]
CASES = lambda f, most: CASE_(f, most) if f == 'UPN' else CASE_('DOWN8', 4) + ' else DOWN4(8)'
CASE_ = lambda f, most: "if (n == 1) " + f + "(1) else if (n == 2) " + f + "(2) else if (n <= 4) " + f + "(4)" + (" else " + f + f"({most})" if most > 4 else "") if (most > 4 or f == "DOWN8") else "if (n == 1) " + f + "(1) else if (n == 2) " + f + "(2) else " + f + "(4)"
cl("for (int k = 0; k < q[2]; k += 4) switch (min(4, q[2] - k)) { case 1: UPN(1) break; case 2: UPN(2) break; case 3: UPN(3) break; default: UPN(4) }", f"for (int k = 0; k < q[2]; k += {NU}) {{ int n = min({NU}, q[2] - k); {CASES('UPN', NU)} }}")
c = F["gpu.cl"]; i = c.index("#define DOWNN(N) {"); j = c.index("SG kernel void down(", i)
DOWN = r'''#define DROW(i) half8 w0 = LOW(v[i]), w1 = HIGH(v[i]), s = (half8)(w0.s01, w0.s45, w1.s01, w1.s45), t = (half8)(w0.s23, w0.s67, w1.s23, w1.s67);      /* a row's 128 columns are two of the four words */
#define DOWN8(N) { half a[8][N]; int pr[N]; for (int j = 0; j < N; j++) { pr[j] = PAIR(j); for (int i = 0; i < 8; i++) a[i][j] = 0; } \
  LOOP for (int c = 0; c < 9; c++) { ushort4 v[4]; half8 w[8]; for (int i = 0; i < 4; i++) v[i] = RW4(W + c * 512 + i * 128); for (int i = 0; i < 4; i++) { DROW(i) w[2 * i] = s; w[2 * i + 1] = t; } \
    for (int j = 0; j < N; j++) { half8 y = RH8(ZE + pr[j] * I + c * 128); for (int i = 0; i < 8; i++) a[i][j] = chain(w[i], y, a[i][j]); } } \
  for (int j = 0; j < N; j++) for (int i = 0; i < 8; i++) { float v = TOTAL(a[i][j]) * 16 * convert_float(sc[r + i]); if (!L) YE[pr[j] * H + r + i] = v; } }
// 8 pairs: the 8 rows in two halves, to have registers for the sums
#define DOWN4(N) LOOP for (int h = 0; h < 4; h += 2) { half a[4][N]; int pr[N]; for (int j = 0; j < N; j++) { pr[j] = PAIR(j); for (int i = 0; i < 4; i++) a[i][j] = 0; } \
  LOOP for (int c = 0; c < 9; c++) { ushort4 v[4]; half8 w[4]; for (int i = 0; i < 2; i++) v[i] = RW4(W + c * 512 + (h + i) * 128); for (int i = 0; i < 2; i++) { DROW(i) w[2 * i] = s; w[2 * i + 1] = t; } \
    for (int j = 0; j < N; j++) { half8 y = RH8(ZE + pr[j] * I + c * 128); for (int i = 0; i < 4; i++) a[i][j] = chain(w[i], y, a[i][j]); } } \
  for (int j = 0; j < N; j++) for (int i = 0; i < 4; i++) { float v = TOTAL(a[i][j]) * 16 * convert_float(sc[r + 2 * h + i]); if (!L) YE[pr[j] * H + r + 2 * h + i] = v; } }
'''
F["gpu.cl"] = c[:i] + DOWN + c[j:]
cl("for (int k = 0; k < q[2]; k += 4) switch (min(4, q[2] - k)) { case 1: DOWNN(1) break; case 2: DOWNN(2) break; case 3: DOWNN(3) break; default: DOWNN(4) }", f"for (int k = 0; k < q[2]; k += {ND}) {{ int n = min({ND}, q[2] - k); {CASES('DOWNN', ND)} }}"); opts(f"-DHR={HR}")
# one token
c = F["gpu.cl"]; i = c.index("#define RW(w, p) {"); j = c.index("#define END1(n)", i)
F["gpu.cl"] = c[:i] + r'''#define UP1 { int r = c % (I / 2) * 2, k = 0, q[3] = {id, P[9 + 3 * e], 1}; global const half *sc = ES + id * 2 * H; UPN(1) }
#define DOWN1 { int r = c % (H / 8) * 8, k = 0, q[3] = {id, P[9 + 3 * e], 1}; global const half *sc = ES + id * 2 * H + H; DOWN8(1) }
''' + c[j:]
cl("int e = c / (per), id = P[8 + 3 * e], pr = P[400 + P[9 + 3 * e]];", "int e = c / (per), id = P[8 + 3 * e];")
# inputs: every fourth column of 64 next to each other
cl("evens first within 32 columns for INT4 bytes", "for the experts in the order of the weights' words: vector j * 4 + k, lane l of a block of 256 is column k * 64 + l * 4 + j")
cl("global half *d = XE + t * H + s * 128 + l / 2 + (l & 1) * 16;\n  d[0] = e.s0; d[8] = e.s1; d[32] = e.s2; d[40] = e.s3; d[64] = e.s4; d[72] = e.s5; d[96] = e.s6; d[104] = e.s7;", "global half *d = XE + t * H + (s & ~1) * 128 + (s & 1) * 32 + l / 4 + (l & 3) * 64;\n  d[0] = e.s0; d[4] = e.s1; d[8] = e.s2; d[12] = e.s3; d[16] = e.s4; d[20] = e.s5; d[24] = e.s6; d[28] = e.s7;")
import re
for dead in ("MADI", "EVEN", "ODD", "D2"): F["gpu.cl"] = re.sub(r"#define " + dead + r"\(.*\n", "", F["gpu.cl"])
