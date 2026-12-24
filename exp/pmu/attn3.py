# attention for long contexts. attn1: a block's keys requested at once. attn4: 4 tokens share the reads; 4 threads score a block each, then each sums a quarter of the value columns
g = F["gpu.cl"]; a = g.index("// one token, one key head, its three query heads."); b = g.index("#ifdef BIG\nATTN(attn8, 8)"); e = g.index("#endif\n", b) + 7
new = '''// Attention: one key head and its three query heads. Keys are stored [block of 16 positions][128][16], values [position][128]. The sums run over 16 strands of blocks (block
// number mod 16), and the strands are added in order, so that the result is the same to the bit whatever the batch size
#ifdef BIG
#define STRAND(lo, k) ((lo) / 16 + (((k) - (lo) / 16) & 15))
#define KQ(k, z, c, e) convert_float(hsum8(k * (half8)(sub_group_broadcast(z.s##c, e), sub_group_broadcast(z.s##c, e + 1), sub_group_broadcast(z.s##c, e + 2), sub_group_broadcast(z.s##c, e + 3), sub_group_broadcast(z.s##c, e + 4), sub_group_broadcast(z.s##c, e + 5), sub_group_broadcast(z.s##c, e + 6), sub_group_broadcast(z.s##c, e + 7))))
#define ATT_ARGS global const half *Q, global const half *KC, global const half *VC, global const float *B, global const float *SK, global const float *Y, global half *O, global const int *U, int full, int cap, local float *S
#define SCORE(a, i, q, lo, b) { int at = 1039 - (q) + (b) * 16, p = (b) * 16 + l; float e = a * 0.08838834764f + (at >= 0 ? RF1(B + (i) * 1056 + min(at, 1039)) : 0.f); a = p < (lo) || p > (q) ? 0.f : exp(e - 40); }
// one token: 16 threads, a strand each. All keys of a block are requested before any is used: waiting for them one by one took most of the time
SG kernel void attn1(ATT_ARGS) {
  int g = get_group_id(1) & 7, t = get_group_id(1) >> 3, s = get_sub_group_id(), l = L, q = U[1] + t, lo = full ? 0 : max(0, q - 1023); half8 qh[3]; for (int j = 0; j < 3; j++) qh[j] = RH8(Q + (t * 24 + g * 3 + j) * 128);
  float8 o[3] = {0, 0, 0}; float tot[3] = {0, 0, 0}; global const half *K0 = KC + g * cap * 128, *V0 = VC + g * cap * 128;
  LOOP for (int b = STRAND(lo, s); b <= q / 16; b += 16) { int ph = b % (cap / 16) * 2048; float a[3] = {0, 0, 0};
    { half8 k[8], m[8]; for (int i = 0; i < 8; i++) k[i] = RH8(K0 + ph + i * 128); for (int i = 0; i < 8; i++) m[i] = RH8(K0 + ph + 1024 + i * 128);
#define K1(k, i, c) for (int j = 0; j < 3; j++) { a[j] += KQ(k[i], qh[j], c, 0); a[j] += KQ(k[i + 1], qh[j], c, 8); }
      K1(k, 0, 0) K1(k, 2, 1) K1(k, 4, 2) K1(k, 6, 3) K1(m, 0, 4) K1(m, 2, 5) K1(m, 4, 6) K1(m, 6, 7) }
    for (int j = 0; j < 3; j++) { SCORE(a[j], t * 24 + g * 3 + j, q, lo, b) tot[j] += a[j]; }
    for (int h = 0; h < 16; h += 8) { half8 v[8]; for (int i = 0; i < 8; i++) v[i] = RH8(V0 + ph + (h + i) * 128); for (int i = 0; i < 8; i++) { float8 f = F8(v[i]); for (int j = 0; j < 3; j++) o[j] += sub_group_broadcast(a[j], h + i) * f; } } }
  for (int j = 0; j < 3; j++) { intel_sub_group_block_write8((local uint *)(S + s * 400 + j * 128), as_uint8(o[j])); float z = sub_group_reduce_add(tot[j]); if (!l) S[s * 400 + 384 + j] = z; } barrier(CLK_LOCAL_MEM_FENCE);
  for (int j = 0; j < 3; j++) { float z = exp(SK[t * 88 + g * 3 + j] - 40); for (int k = 0; k < 16; k++) z += S[k * 400 + 384 + j]; tot[j] = 1 / z; }
  for (int c = s; c < 24; c += 16) { float v = 0; for (int k = 0; k < 16; k++) v += as_float(intel_sub_group_block_read((local const uint *)(S + k * 400 + c * 16))); int d = (g * 3 + c / 8) * 128 + (c & 7) * 16 + l; O[t * 3072 + d] = convert_half(v * (tot[c / 8] / (1 + exp(-Y[t * ROWS + R_G + d])))); }
}
// four tokens: 4 threads, which take the strands one after another
SG kernel void attn4(ATT_ARGS) {
  int n = get_num_groups(1) / 8, g = get_group_id(1) / n, t = get_group_id(1) % n * 4, s = get_sub_group_id(), l = L, q = U[1] + t, lo = full ? 0 : max(0, q - 1023);
  float2 sum[12]; float z[3]; for (int j = 0; j < 12; j++) sum[j] = 0; for (int j = 0; j < 3; j++) z[j] = exp(SK[(t + s) * 88 + g * 3 + j] - 40); global const half *K0 = KC + g * cap * 128, *V0 = VC + g * cap * 128 + s * 32;
  LOOP for (int k = 0; k < 16; k++) { float2 o[12]; float w[3] = {0, 0, 0}; for (int j = 0; j < 12; j++) o[j] = 0;
    LOOP for (int b = STRAND(lo, k); b <= (q + 3) / 16; b += 64) { int d = b + s * 16, ph = d % (cap / 16) * 2048; float a[12]; for (int j = 0; j < 12; j++) a[j] = 0;
LOOP for (int c = 0; c < 4; c++) { half2 z4[12]; for (int j = 0; j < 12; j++) z4[j] = as_half2(intel_sub_group_block_read_us2((global const ushort *)(Q + ((t + j / 3) * 24 + g * 3 + j % 3) * 128 + c * 32))); half8 k4[4]; for (int i = 0; i < 4; i++) k4[i] = RH8(K0 + ph + (c * 4 + i) * 128);
        for (int j = 0; j < 12; j++) { a[j] += KQ(k4[0], z4[j], 0, 0); a[j] += KQ(k4[1], z4[j], 0, 8); a[j] += KQ(k4[2], z4[j], 1, 0); a[j] += KQ(k4[3], z4[j], 1, 8); } }
      for (int j = 0; j < 12; j++) { SCORE(a[j], (t + j / 3) * 24 + g * 3 + j % 3, q + j / 3, full ? 0 : q + j / 3 - 1023, d) intel_sub_group_block_write((local uint *)(S + s * 192 + j * 16), as_uint(a[j])); } barrier(CLK_LOCAL_MEM_FENCE);
      LOOP for (int m = 0; m < 4; m++) { float x[12]; for (int j = 0; j < 12; j++) x[j] = as_float(intel_sub_group_block_read((local const uint *)(S + m * 192 + j * 16))); for (int j = 0; j < 3; j++) w[j] += x[s * 3 + j]; global const half *V = V0 + (b + m * 16) % (cap / 16) * 2048;
        for (int h = 0; h < 16; h += 8) { half2 v[8]; for (int i = 0; i < 8; i++) v[i] = as_half2(intel_sub_group_block_read_us2((global const ushort *)(V + (h + i) * 128))); for (int i = 0; i < 8; i++) { float2 f = convert_float2(v[i]); for (int j = 0; j < 12; j++) o[j] += sub_group_broadcast(x[j], h + i) * f; } } } barrier(CLK_LOCAL_MEM_FENCE); }
    for (int j = 0; j < 12; j++) sum[j] += o[j]; for (int j = 0; j < 3; j++) z[j] += sub_group_reduce_add(w[j]); }
  if (l < 3) S[s * 3 + l] = 1 / z[l]; barrier(CLK_LOCAL_MEM_FENCE);
  for (int j = 0; j < 12; j++) { int u = t + j / 3, d = (g * 3 + j % 3) * 128 + s * 32; float2 y = as_float2(intel_sub_group_block_read2((global const uint *)(Y + u * ROWS + R_G + d))); intel_sub_group_block_write_us2((global ushort *)(O + u * 3072 + d), as_ushort2(convert_half2(sum[j] * (S[j] / (1 + exp(-y)))))); }
}
#endif
'''
F["gpu.cl"] = g[:a] + new + g[e:]
A4 = globals().get("A4", 9)
py('[(s.L.g_use(p), add(k, (Q, KC, VC, B, SK, Y, O, U, i(full), i(cap), loc(n * 400)), n * 16, 8, n * 16, lo=a, hi=b)) for p, k, n, a, b in ((s.main, "attn", 16, 1, 8), (s.big, "attn8", 8, 9, MT))]; s.L.g_use(s.main)',
   f's.L.g_use(s.big); a = (Q, KC, VC, B, SK, Y, O, U, i(full), i(cap)); add("attn1", (*a, loc(16 * 400)), 16 * 16, 8, 16 * 16, hi={A4 - 1}); add("attn4", (*a, loc(768)), 4 * 16, 8, 4 * 16, 4, lo={A4}); s.L.g_use(s.main)')
