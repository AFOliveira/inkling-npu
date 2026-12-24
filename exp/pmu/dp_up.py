# `up` with 8-bit inputs and the GPU's 4-way integer dot product
cl("inline void experts_input(global half *X, global half *XE, int t, int s, float8 x) {     // plain for the router, for the experts in the order of the weights' words: vector j * 4 + k, lane l of a block of 256 is column k * 64 + l * 4 + j\n", '''// For the router as they are, for the experts as 8-bit integers in the order of the weights' bytes: column c * 256 + k * 64 + l * 4 + j is byte 32 k + 2 l + j / 2 of the
// low (j even) or high nibbles. A 32-bit lane of the GPU then holds columns with the same (column / 8) % 16: those share a scale, kept behind the row
#define XEROW 2368
inline void experts_input(local float *S, global half *X, global char *XE, int t, int s, float8 x) {
  int l = L, h = l >> 3; WH8(X + t * H + s * 128, convert_half8(x / XS)); float8 y = fabs(x), b = 1e-9f; global char *d = XE + t * XEROW + (s >> 1) * 256 + (s & 1) * 64 + (l & 1) * 128 + (l >> 2) * 2 + ((l >> 1) & 1);
#define MX(v) { float p = sub_group_reduce_max(h ? 0.f : y.s##v), q = sub_group_reduce_max(h ? y.s##v : 0.f); if (!l) { S[s * 16 + 2 * v] = p; S[s * 16 + 2 * v + 1] = q; } }
  MX(0) MX(1) MX(2) MX(3) MX(4) MX(5) MX(6) MX(7) barrier(CLK_LOCAL_MEM_FENCE); float m = 1e-9f; for (int k = 0; k < 18; k++) m = fmax(m, as_float(intel_sub_group_block_read((local const uint *)(S + k * 16)))); m /= 127; if (!s) ((global float *)(XE + t * XEROW + H))[l] = m;
#define PUT(v) { float z = sub_group_shuffle(m, 2 * v + h); d[(v >> 2) * 32 + (v & 3) * 8] = convert_char(rint(y.s##v / z)); }
  y = x; PUT(0) PUT(1) PUT(2) PUT(3) PUT(4) PUT(5) PUT(6) PUT(7)
}
''')
c = F["gpu.cl"]; i = c.index("  int l = L; half8 e = convert_half8(x / XS); WH8(X + t * H + s * 128, e); global half *d"); j = c.index("\n}\n", i) + 3; F["gpu.cl"] = c[:i] + c[j:]
cl("experts_input(X, XE, t, s, x); else", "experts_input(S, X, XE, t, s, x); else"); cl("experts_input(X, XE, t, s, x * inv", "experts_input(S, X, XE, t, s, x * inv")
c = F["gpu.cl"]; i = c.index("#define UPN(N) {"); j = c.index("// Experts. Threads claim", i)
F["gpu.cl"] = (c[:i] + r'''int __builtin_IB_dp4a_ss(int c, int a, int b) __attribute__((const));
#define DOT(s, a, b) s = __builtin_IB_dp4a_ss(s, as_int(a), as_int(b));      /* s + the 4 products of bytes */
#define UPN(N) { int a[4][N], pr[N]; for (int j = 0; j < N; j++) { pr[j] = PAIR(j); for (int i = 0; i < 4; i++) a[i][j] = 0; } \
  LOOP for (int c = 0; c < 9; c++) { uint2 u[4], w[4]; for (int i = 0; i < 4; i++) u[i] = intel_sub_group_block_read2((global const uint *)(W + c * 512 + i * 128)); for (int i = 0; i < 4; i++) { w[i] = u[i] << 4 & 0xF0F0F0F0; u[i] &= 0xF0F0F0F0; } \
    for (int j = 0; j < N; j++) { uint4 x = intel_sub_group_block_read4((global const uint *)(XE + (pr[j] >> 3) * XEROW + c * 256)); for (int i = 0; i < 4; i++) DOT(a[i][j], w[i].s0, x.s0) for (int i = 0; i < 4; i++) DOT(a[i][j], w[i].s1, x.s1) for (int i = 0; i < 4; i++) DOT(a[i][j], u[i].s0, x.s2) for (int i = 0; i < 4; i++) DOT(a[i][j], u[i].s1, x.s3) } } \
  for (int j = 0; j < N; j++) { float z = as_float(intel_sub_group_block_read((global const uint *)(XE + (pr[j] >> 3) * XEROW + H))) / 16; for (int i = 0; i < 2; i++) { float ga = sub_group_reduce_add(convert_float(a[i][j]) * z) * convert_float(sc[r + i]), up = sub_group_reduce_add(convert_float(a[2 + i][j]) * z) * convert_float(sc[r + i + I]); int c = r + i; \
    if (!L) ZE[pr[j] * I + (c & ~127) + (c & 3) * 32 + ((c >> 6) & 1) * 16 + ((c & 63) >> 2)] = convert_half(th(ga * .25f) * 4 / (1 + native_exp(-ga)) * th(up * .04f) * 25 / XS); } } }
''' + c[j:]).replace("global const half *XE", "global const char *XE").replace("global half *XE", "global char *XE")
F["gpu.py"] = F["gpu.py"].replace("loc(18 * 8)", "loc(18 * 16)"); py("XE, ZE, YE, P, GX, GS, GZ, RO = ", "XE, ZE, YE, P, GX, GS, GZ, RO = "); py("D(MT, H), D(MT, H), D(MT, H, t=h2), D(MT * 8, 1152, t=h2)", "D(MT, H), D(MT, H), D(MT, H + 64, t=np.int8), D(MT * 8, 1152, t=h2)")
