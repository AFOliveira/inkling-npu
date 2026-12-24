# keys, values and queries in 8 bits, a scale per vector. A block of 16 positions: 2,048 bytes and 16 scales
g = F["gpu.cl"]
def r(a, b, n=1):
    global g
    assert g.count(a) == n, (a[:100], g.count(a)); g = g.replace(a, b)
def upto(a, b, new):
    global g
    i = g.index(a); j = g.index(b, i); g = g[:i] + new + g[j:]
r("// per token 64 pieces: 24 queries", '''// A vector of 128 in 8 bits: bytes and one scale. Lane l packs its columns into words l and 16 + l
#define KVB 2112      /* bytes per block of 16 positions: 32 x 16 x 4 (keys) or 4 x 16 x 32 (values), then 16 scales */
inline float scale8(float8 x) { float8 y = fabs(x); float4 a = fmax(y.lo, y.hi); a.lo = fmax(a.lo, a.hi); return sub_group_reduce_max(fmax(a.s0, a.s1)) / 127 + 1e-12f; }
// per token 64 pieces: 24 queries''')
r("WH8(Q + (t * 24 + j) * 128, convert_half8(q * fmin(1.f, 22.627417f * rsqrt(n + 1e-9f)) * tau)); }",
  "q *= fmin(1.f, 22.627417f * rsqrt(n + 1e-9f)) * tau; float b = scale8(q); char8 y8 = convert_char8(rint(q / b)); global uint *d = (global uint *)(Q + (t * 24 + j) * 128); intel_sub_group_block_write2(d, (uint2)(as_uint(y8.lo), as_uint(y8.hi))); intel_sub_group_block_write(d + 32, as_uint(b)); }")
upto("if (v) { half8 y = convert_half8(z * rsqrt", "  else { int h = j - 40;", '''global uchar *D = (global uchar *)(v ? VC : KC) + (h * (cap / 16) + c / 16) * KVB; int p16 = c & 15; z *= v ? rsqrt(n / 128 + 1e-12f) : fmin(1.f, 22.627417f * rsqrt(n + 1e-9f)); float b = scale8(z); char8 y8 = convert_char8(rint(z / b)); if (!l) ((global float *)(D + 2048))[p16] = b;
    if (v) { uchar8 u = as_uchar8(y8); D += p16 * 32; intel_sub_group_block_write_uc2(D, u.s01); intel_sub_group_block_write_uc2(D + 512, u.s23); intel_sub_group_block_write_uc2(D + 1024, u.s45); intel_sub_group_block_write_uc2(D + 1536, u.s67); }
    else { global uint *d = (global uint *)D + l * 16 + p16; d[0] = as_uint(y8.lo); d[256] = as_uint(y8.hi); } }
''')
r("global const half *p = (j & 8 ? VC : KC) + (h * cap + b * 32) * 128; if (b * 32 < min(q, 256)) z = ahead(p, 8);", "global const uchar *p = (global const uchar *)(j & 8 ? VC : KC) + (h * (cap / 16) + b * 4) * KVB; if (b * 64 < min(q, 256)) z = ahead(p, 8);")
r("// brings kb KB into the GPU cache.", "#define KVB 2112\n// brings kb KB into the GPU cache."); r("#define KVB 2112      /*", "/* KVB")
# the kernels
r("values [block][4 x 32 columns][16][32].", "values [block][4 x 32 columns][16][32], both in 8 bits with a scale per position behind the block.")
r("#define SCORE(a, i, q, lo, b) {", "#define QS(i) RF1((global const float *)(Q + (i) * 128) + 32)\n#define KS(P) as_float(intel_sub_group_block_read((global const uint *)((P) + 2048)))\n#define SCORE(a, i, q, lo, b) {")
upto("SG kernel void attn1(ATT_ARGS) {", "SG kernel void attn4(", '''#define V4(i, h, x, y) { float8 f = convert_float8(as_char8(v[i])); for (int j = 0; j < 3; j++) { float w = sub_group_broadcast(a[j], (h) * 4); o[j].s##x += w * f.s0; o[j].s##y += w * f.s1; w = sub_group_broadcast(a[j], (h) * 4 + 1); o[j].s##x += w * f.s2; o[j].s##y += w * f.s3; w = sub_group_broadcast(a[j], (h) * 4 + 2); o[j].s##x += w * f.s4; o[j].s##y += w * f.s5; w = sub_group_broadcast(a[j], (h) * 4 + 3); o[j].s##x += w * f.s6; o[j].s##y += w * f.s7; } }
SG kernel void attn1(ATT_ARGS) {
  int g = get_group_id(1) & 7, t = get_group_id(1) >> 3, s = get_sub_group_id(), l = L, q = U[1] + t, lo = full ? 0 : max(0, q - 1023); uint2 qh[3]; float qs[3]; for (int j = 0; j < 3; j++) { qh[j] = RU2(Q + (t * 24 + g * 3 + j) * 128); qs[j] = QS(t * 24 + g * 3 + j); }
  float8 o[3] = {0, 0, 0}; float tot[3] = {0, 0, 0}; global const uchar *K0 = (global const uchar *)KC + g * (cap / 16) * KVB, *V0 = (global const uchar *)VC + g * (cap / 16) * KVB;
  LOOP for (int b = STRAND(lo, s); b <= q / 16; b += 16) { int ph = b % (cap / 16) * KVB; int c[3] = {0, 0, 0}; float a[3];
    { uint8 k[4]; for (int i = 0; i < 4; i++) k[i] = intel_sub_group_block_read8((global const uint *)(K0 + ph + i * 512)); float ks = KS(K0 + ph);
#define K8(i, z, e) for (int j = 0; j < 3; j++) { DOT(c[j], k[i].s0, sub_group_broadcast(qh[j].s##z, e)) DOT(c[j], k[i].s1, sub_group_broadcast(qh[j].s##z, e + 1)) DOT(c[j], k[i].s2, sub_group_broadcast(qh[j].s##z, e + 2)) DOT(c[j], k[i].s3, sub_group_broadcast(qh[j].s##z, e + 3)) DOT(c[j], k[i].s4, sub_group_broadcast(qh[j].s##z, e + 4)) DOT(c[j], k[i].s5, sub_group_broadcast(qh[j].s##z, e + 5)) DOT(c[j], k[i].s6, sub_group_broadcast(qh[j].s##z, e + 6)) DOT(c[j], k[i].s7, sub_group_broadcast(qh[j].s##z, e + 7)) }
      K8(0, 0, 0) K8(1, 0, 8) K8(2, 1, 0) K8(3, 1, 8) for (int j = 0; j < 3; j++) a[j] = convert_float(c[j]) * (ks * qs[j]); }
    { uchar8 v[16]; for (int i = 0; i < 16; i++) v[i] = intel_sub_group_block_read_uc8(V0 + ph + i * 128); float vs = KS(V0 + ph); for (int j = 0; j < 3; j++) { SCORE(a[j], t * 24 + g * 3 + j, q, lo, b) tot[j] += a[j]; a[j] *= vs; }
      V4(0, 0, 0, 1) V4(1, 1, 0, 1) V4(2, 2, 0, 1) V4(3, 3, 0, 1) V4(4, 0, 2, 3) V4(5, 1, 2, 3) V4(6, 2, 2, 3) V4(7, 3, 2, 3) V4(8, 0, 4, 5) V4(9, 1, 4, 5) V4(10, 2, 4, 5) V4(11, 3, 4, 5) V4(12, 0, 6, 7) V4(13, 1, 6, 7) V4(14, 2, 6, 7) V4(15, 3, 6, 7) } }
  for (int j = 0; j < 3; j++) { intel_sub_group_block_write8((local uint *)(S + s * 400 + j * 128), as_uint8(o[j])); float z = sub_group_reduce_add(tot[j]); if (!l) S[s * 400 + 384 + j] = z; } barrier(CLK_LOCAL_MEM_FENCE);
  for (int j = 0; j < 3; j++) { float z = exp(SK[t * 88 + g * 3 + j] - 40); for (int k = 0; k < 16; k++) z += S[k * 400 + 384 + j]; tot[j] = 1 / z; }
  for (int c = s; c < 24; c += 16) { float v = 0; for (int k = 0; k < 16; k++) v += as_float(intel_sub_group_block_read((local const uint *)(S + k * 400 + c * 16))); int d = (g * 3 + c / 8) * 128 + (c & 7) * 16 + l; O[t * 3072 + d] = convert_half(v * (tot[c / 8] / (1 + exp(-Y[t * ROWS + R_G + d])))); }
}
// four tokens: 4 threads, which take the strands one after another
''')
r("global const half *K0 = KC + g * cap * 128, *V0 = VC + g * cap * 128 + s * 512; int last", "global const uchar *K0 = (global const uchar *)KC + g * (cap / 16) * KVB, *V0 = (global const uchar *)VC + g * (cap / 16) * KVB; int last")
upto("int d = b + s * 16, ph = d % (cap / 16) * 2048; float a[12];", "      for (int u = 0; u < 4; u++) { int at", '''int d = b + s * 16, ph = d % (cap / 16) * KVB, n8[12]; float a[12]; for (int j = 0; j < 12; j++) { n8[j] = 0; a[j] = 0; }
      if (d <= last) { LOOP for (int c = 0; c < 2; c++) { uint z4[12]; for (int j = 0; j < 12; j++) z4[j] = intel_sub_group_block_read((global const uint *)(Q + ((t + j / 3) * 24 + g * 3 + j % 3) * 128) + c * 16); uint8 k4[2]; for (int i = 0; i < 2; i++) k4[i] = intel_sub_group_block_read8((global const uint *)(K0 + ph + c * 1024 + i * 512));
#define K9(i) for (int j = 0; j < 12; j++) { DOT(n8[j], k4[i].s0, sub_group_broadcast(z4[j], i * 8)) DOT(n8[j], k4[i].s1, sub_group_broadcast(z4[j], i * 8 + 1)) DOT(n8[j], k4[i].s2, sub_group_broadcast(z4[j], i * 8 + 2)) DOT(n8[j], k4[i].s3, sub_group_broadcast(z4[j], i * 8 + 3)) DOT(n8[j], k4[i].s4, sub_group_broadcast(z4[j], i * 8 + 4)) DOT(n8[j], k4[i].s5, sub_group_broadcast(z4[j], i * 8 + 5)) DOT(n8[j], k4[i].s6, sub_group_broadcast(z4[j], i * 8 + 6)) DOT(n8[j], k4[i].s7, sub_group_broadcast(z4[j], i * 8 + 7)) }
          K9(0) K9(1) }
        float ks = KS(K0 + ph); for (int j = 0; j < 12; j++) a[j] = convert_float(n8[j]) * (ks * QS((t + j / 3) * 24 + g * 3 + j % 3)); }
''')
r("global const half *V = V0 + (b + m * 16) % (cap / 16) * 2048; half8 v[4]; for (int i = 0; i < 4; i++) v[i] = RH8(V + i * 128);", "global const uchar *V = V0 + (b + m * 16) % (cap / 16) * KVB; float vs = KS(V); for (int j = 0; j < 12; j++) x[j] *= vs; V += s * 512; uchar8 v[4]; for (int i = 0; i < 4; i++) v[i] = intel_sub_group_block_read_uc8(V + i * 128);")
r("float2 y = convert_float2(v[i].s##f);", "float2 y = convert_float2(as_char2(v[i].s##f));")
F["gpu.cl"] = g
py("KC, VC = D(RR, 1024, t=h2), D(RR, 1024, t=h2), D(RR, H, t=h2), D(RR, H, t=h2), D(8, cap, 128, t=h2), D(8, cap, 128, t=h2);", "KC, VC = D(RR, 1024, t=h2), D(RR, 1024, t=h2), D(RR, H, t=h2), D(RR, H, t=h2), D(8, cap // 16, 2112, t=np.uint8), D(8, cap // 16, 2112, t=np.uint8);")
py("yield X + (h * cap + u % c * 16) * 256, (v - u) * 4096", "yield X + (h * c + u % c) * 2112, (v - u) * 2112")
