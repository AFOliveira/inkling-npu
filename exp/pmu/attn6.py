# as attn3.py, with the values stored in blocks as well. attn1: a block's keys requested at once. attn4: 4 tokens share the reads; 4 threads score a block each, then each sums a quarter of the value columns
g = F["gpu.cl"]; a = g.index("// one token, one key head, its three query heads."); b = g.index("#ifdef BIG\nATTN(attn8, 8)"); e = g.index("#endif\n", b) + 7
new = r'''// Attention: one key head and its three query heads. Keys are stored [block of 16 positions][128][16], values [block][4 x 32 columns][16][32]. The sums run over 16 strands of blocks (block
// number mod 16), and the strands are added in order, so that the result is the same to the bit whatever the batch size
#ifdef BIG
#define STRAND(lo, k) ((lo) / 16 + (((k) - (lo) / 16) & 15))
#define KQ(k, z, c, e) convert_float(mad(k.s7, sub_group_broadcast(z.s##c, e + 7), mad(k.s6, sub_group_broadcast(z.s##c, e + 6), mad(k.s5, sub_group_broadcast(z.s##c, e + 5), mad(k.s4, sub_group_broadcast(z.s##c, e + 4), mad(k.s3, sub_group_broadcast(z.s##c, e + 3), mad(k.s2, sub_group_broadcast(z.s##c, e + 2), mad(k.s1, sub_group_broadcast(z.s##c, e + 1), k.s0 * sub_group_broadcast(z.s##c, e)))))))))
#define ATT_ARGS global const half *Q, global const half *KC, global const half *VC, global const float *B, global const float *SK, global const float *Y, global half *O, global const int *U, int full, int cap, local float *S
#define SCORE(a, i, q, lo, b) { int at = 1039 - (q) + (b) * 16, p = (b) * 16 + l; float e = -40; if (at >= 0) e += RF1(B + (i) * 1056 + min(at, 1039)); a = (p < (lo) || p > (q) ? 0.f : 1.f) * native_exp(mad(a, 0.08838834764f, e)); }
#define V4(i, h, x, y) { float8 f = F8(v[i]); for (int j = 0; j < N_; j++) { float w = sub_group_broadcast(a[j], (h) * 4); o[j].s##x += w * f.s0; o[j].s##y += w * f.s1; w = sub_group_broadcast(a[j], (h) * 4 + 1); o[j].s##x += w * f.s2; o[j].s##y += w * f.s3; w = sub_group_broadcast(a[j], (h) * 4 + 2); o[j].s##x += w * f.s4; o[j].s##y += w * f.s5; w = sub_group_broadcast(a[j], (h) * 4 + 3); o[j].s##x += w * f.s6; o[j].s##y += w * f.s7; } }
#define K1(k, i, c) for (int j = 0; j < N_; j++) { a[j] += KQ(k[i], qh[j], c, 0); a[j] += KQ(k[i + 1], qh[j], c, 8); }
#define VALL { enum { N_ = 3 }; half8 v[8]; for (int i = 0; i < 8; i++) v[i] = RH8(V0 + ph + i * 128); V4(0, 0, 0, 1) V4(1, 1, 0, 1) V4(2, 2, 0, 1) V4(3, 3, 0, 1) V4(4, 0, 2, 3) V4(5, 1, 2, 3) V4(6, 2, 2, 3) V4(7, 3, 2, 3) } \
  { enum { N_ = 3 }; half8 v[8]; for (int i = 0; i < 8; i++) v[i] = RH8(V0 + ph + 1024 + i * 128); V4(0, 0, 4, 5) V4(1, 1, 4, 5) V4(2, 2, 4, 5) V4(3, 3, 4, 5) V4(4, 0, 6, 7) V4(5, 1, 6, 7) V4(6, 2, 6, 7) V4(7, 3, 6, 7) }
#define VHALF(p, x, y) { enum { N_ = 6 }; half8 v[4]; for (int i = 0; i < 4; i++) v[i] = RH8(V0 + ph + p * 512 + i * 128); V4(0, 0, x, y) V4(1, 1, x, y) V4(2, 2, x, y) V4(3, 3, x, y) }
#define KALL { enum { N_ = 3 }; half8 k[8], m[8]; for (int i = 0; i < 8; i++) k[i] = RH8(K0 + ph + i * 128); for (int i = 0; i < 8; i++) m[i] = RH8(K0 + ph + 1024 + i * 128); K1(k, 0, 0) K1(k, 2, 1) K1(k, 4, 2) K1(k, 6, 3) K1(m, 0, 4) K1(m, 2, 5) K1(m, 4, 6) K1(m, 6, 7) }
#define KLOOP LOOP for (int c = 0; c < 4; c++) { half2 z4[6]; for (int j = 0; j < 6; j++) z4[j] = as_half2(intel_sub_group_block_read_us2((global const ushort *)(Q + ((t + j / 3) * 24 + g * 3 + j % 3) * 128 + c * 32))); half8 k4[4]; for (int i = 0; i < 4; i++) k4[i] = RH8(K0 + ph + (c * 4 + i) * 128); \
    for (int j = 0; j < 6; j++) { a[j] += KQ(k4[0], z4[j], 0, 0); a[j] += KQ(k4[1], z4[j], 0, 8); a[j] += KQ(k4[2], z4[j], 1, 0); a[j] += KQ(k4[3], z4[j], 1, 8); } }
#define ORDER atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acq_rel, memory_scope_sub_group);
// one or two tokens (NT): 16 threads, a strand each. All keys of a block are requested before any is used: waiting for them one by one took most of the time
#define Q3(N) half8 qh[N]; for (int j = 0; j < N; j++) qh[j] = RH8(Q + ((t + j / 3) * 24 + g * 3 + j % 3) * 128);
#define Q6(N)
#define ATTN12(name, NT, N, QLOAD, KLOADS, VLOADS, SIZE) SG kernel void name(ATT_ARGS) { \
  int g = get_group_id(1) & 7, t = (get_group_id(1) >> 3) * NT, s = get_sub_group_id(), l = L, q = U[1] + t, lo = full ? 0 : max(0, q - 1023), last = (q + NT - 1) / 16; QLOAD(N) \
  float8 o[N]; float tot[N]; for (int j = 0; j < N; j++) { o[j] = 0; tot[j] = 0; } global const half *K0 = KC + g * cap * 128, *V0 = VC + g * cap * 128; \
  LOOP for (int b = STRAND(lo, s); b <= last; b += 16) { int ph = b % (cap / 16) * 2048; float a[N]; for (int j = 0; j < N; j++) a[j] = 0; \
    KLOADS \
    for (int j = 0; j < N; j++) { SCORE(a[j], (t + j / 3) * 24 + g * 3 + j % 3, q + j / 3, full ? 0 : q + j / 3 - 1023, b) tot[j] += a[j]; } \
    VLOADS } \
  for (int j = 0; j < N; j++) { intel_sub_group_block_write8((local uint *)(S + s * SIZE + j * 128), as_uint8(o[j])); float z = sub_group_reduce_add(tot[j]); if (!l) S[s * SIZE + N * 128 + j] = z; } barrier(CLK_LOCAL_MEM_FENCE); \
  for (int j = 0; j < N; j++) { float z = exp(SK[(t + j / 3) * 88 + g * 3 + j % 3] - 40); for (int k = 0; k < 16; k++) z += S[k * SIZE + N * 128 + j]; tot[j] = 1 / z; } \
  for (int c = s; c < N * 8; c += 16) { float v = 0; for (int k = 0; k < 16; k++) v += as_float(intel_sub_group_block_read((local const uint *)(S + k * SIZE + c * 16))); float f = 0; for (int j = 0; j < N; j++) f = j == c / 8 ? tot[j] : f; int u = t + c / 24, d = (g * 3 + c / 8 % 3) * 128 + (c & 7) * 16 + l; O[u * 3072 + d] = convert_half(v * (f / (1 + exp(-Y[u * ROWS + R_G + d])))); } \
}
ATTN12(attn1, 1, 3, Q3, KALL, VALL, 400)
ATTN12(attn2, 2, 6, Q6, KLOOP, VHALF(0, 0, 1) ORDER VHALF(1, 2, 3) ORDER VHALF(2, 4, 5) ORDER VHALF(3, 6, 7), 800)
// four tokens: 4 threads, which take the strands one after another
SG kernel void attn4(ATT_ARGS) {
  int n = get_num_groups(1) / 8, g = get_group_id(1) / n, t = get_group_id(1) % n * 4, s = get_sub_group_id(), l = L, q = U[1] + t, lo = full ? 0 : max(0, q - 1023);
  float2 sum[12]; float z[3]; for (int j = 0; j < 12; j++) sum[j] = 0; for (int j = 0; j < 3; j++) z[j] = exp(SK[(t + s) * 88 + g * 3 + j] - 40); global const half *K0 = KC + g * cap * 128, *V0 = VC + g * cap * 128 + s * 512; int last = (q + 3) / 16;
  LOOP for (int k = 0; k < 16; k++) { float2 o[12]; float w[3] = {0, 0, 0}; for (int j = 0; j < 12; j++) o[j] = 0;
    LOOP for (int b = STRAND(lo, k); b <= last; b += 64) { int d = b + s * 16, ph = d % (cap / 16) * 2048; float a[12]; for (int j = 0; j < 12; j++) a[j] = 0;
if (d <= last) LOOP for (int c = 0; c < 4; c++) { half2 z4[12]; for (int j = 0; j < 12; j++) z4[j] = as_half2(intel_sub_group_block_read_us2((global const ushort *)(Q + ((t + j / 3) * 24 + g * 3 + j % 3) * 128 + c * 32))); half8 k4[4]; for (int i = 0; i < 4; i++) k4[i] = RH8(K0 + ph + (c * 4 + i) * 128);
        for (int j = 0; j < 12; j++) { a[j] += KQ(k4[0], z4[j], 0, 0); a[j] += KQ(k4[1], z4[j], 0, 8); a[j] += KQ(k4[2], z4[j], 1, 0); a[j] += KQ(k4[3], z4[j], 1, 8); } }
      for (int u = 0; u < 4; u++) { int at = 1039 - q - u + d * 16, p = d * 16 + l - q - u; float m = p > 0 || (!full && p < -1023) ? 0.f : 1.f, e[3] = {-40, -40, -40}; if (at >= 0) { global const float *R = B + ((t + u) * 24 + g * 3) * 1056 + min(at, 1039); for (int j = 0; j < 3; j++) e[j] += RF1(R + j * 1056); }
        for (int j = 0; j < 3; j++) a[u * 3 + j] = m * native_exp(mad(a[u * 3 + j], 0.08838834764f, e[j])); } intel_sub_group_block_write8((local uint *)(S + s * 192), as_uint8((float8)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]))); intel_sub_group_block_write4((local uint *)(S + s * 192 + 128), as_uint4((float4)(a[8], a[9], a[10], a[11]))); barrier(CLK_LOCAL_MEM_FENCE);
      LOOP for (int m = 0; m < 4 && b + m * 16 <= last; m++) { float8 y8 = as_float8(intel_sub_group_block_read8((local const uint *)(S + m * 192))); float4 y4 = as_float4(intel_sub_group_block_read4((local const uint *)(S + m * 192 + 128))); float x[12] = {y8.s0, y8.s1, y8.s2, y8.s3, y8.s4, y8.s5, y8.s6, y8.s7, y4.s0, y4.s1, y4.s2, y4.s3};
        for (int j = 0; j < 3; j++) w[j] += x[s * 3 + j]; global const half *V = V0 + (b + m * 16) % (cap / 16) * 2048; half8 v[4]; for (int i = 0; i < 4; i++) v[i] = RH8(V + i * 128);
#define V2(i, e, f) { float2 y = convert_float2(v[i].s##f); for (int j = 0; j < 12; j++) o[j] += sub_group_broadcast(x[j], i * 4 + e) * y; }
        V2(0, 0, 01) V2(0, 1, 23) V2(0, 2, 45) V2(0, 3, 67) V2(1, 0, 01) V2(1, 1, 23) V2(1, 2, 45) V2(1, 3, 67) V2(2, 0, 01) V2(2, 1, 23) V2(2, 2, 45) V2(2, 3, 67) V2(3, 0, 01) V2(3, 1, 23) V2(3, 2, 45) V2(3, 3, 67) } barrier(CLK_LOCAL_MEM_FENCE); }
    for (int j = 0; j < 12; j++) sum[j] += o[j]; for (int j = 0; j < 3; j++) z[j] += sub_group_reduce_add(w[j]); }
  if (l < 3) S[s * 3 + l] = 1 / z[l]; barrier(CLK_LOCAL_MEM_FENCE);
  for (int j = 0; j < 12; j++) { int u = t + j / 3, d = (g * 3 + j % 3) * 128 + s * 32; float2 y = as_float2(intel_sub_group_block_read2((global const uint *)(Y + u * ROWS + R_G + d))); intel_sub_group_block_write_us2((global ushort *)(O + u * 3072 + d), as_ushort2(convert_half2(sum[j] * (S[j] / (1 + exp(-y)))))); }
}
#endif
'''
F["gpu.cl"] = g[:a] + new + g[e:]
cl("if (v) WH8(VC + (h * cap + c) * 128, convert_half8(z * rsqrt(n / 128 + 1e-12f)));", "if (v) { half8 y = convert_half8(z * rsqrt(n / 128 + 1e-12f)); global ushort *d = (global ushort *)(VC + (h * cap + (c & ~15)) * 128 + (c & 15) * 32); intel_sub_group_block_write_us2(d, as_ushort2(y.s01)); intel_sub_group_block_write_us2(d + 512, as_ushort2(y.s23)); intel_sub_group_block_write_us2(d + 1024, as_ushort2(y.s45)); intel_sub_group_block_write_us2(d + 1536, as_ushort2(y.s67)); }")
A4 = globals().get("A4", 40); A2 = globals().get("A2", 2)
py('[(s.L.g_use(p), add(k, (Q, KC, VC, B, SK, Y, O, U, i(full), i(cap), loc(n * 400)), n * 16, 8, n * 16, lo=a, hi=b)) for p, k, n, a, b in ((s.main, "attn", 16, 1, 8), (s.big, "attn8", 8, 9, MT))]; s.L.g_use(s.main)',
   f's.L.g_use(s.big); a = (Q, KC, VC, B, SK, Y, O, U, i(full), i(cap)); add("attn1", (*a, loc(16 * 400)), 16 * 16, 8, 16 * 16, hi={A2 - 1}); add("attn2", (*a, loc(16 * 800)), 16 * 16, 8, 16 * 16, 2, lo={A2}, hi={A4 - 1}); add("attn4", (*a, loc(768)), 4 * 16, 8, 4 * 16, 4, lo={A4}); s.L.g_use(s.main)')
