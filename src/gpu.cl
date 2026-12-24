// Inkling 2 Mini on the Arc iGPU: one layer visit is a chain of these kernels. States are fp32, weights INT4/INT8/fp16, matrix inputs fp16.
// Everything stays on the GPU between visits, including the choice of experts. Tokens t of a batch sit at positions pos+t; caches are rings indexed by
// position, so dropping tokens at the end of a batch only means not advancing pos.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define SG __attribute__((intel_reqd_sub_group_size(16)))
#define H 2304
#define I 1152
#define L get_sub_group_local_id()
#define RF8(p) as_float8(intel_sub_group_block_read8((global const uint *)(p)))
#define RF1(p) as_float(intel_sub_group_block_read((global const uint *)(p)))
#define RH1(p) as_half(intel_sub_group_block_read_us((global const ushort *)(p)))
#define RH8(p) as_half8(intel_sub_group_block_read_us8((global const ushort *)(p)))
#define WF8(p, v) intel_sub_group_block_write8((global uint *)(p), as_uint8(v))
#define WH8(p, v) intel_sub_group_block_write_us8((global ushort *)(p), as_ushort8(v))
#define F8(x) convert_float8(x)
#define KVB 2112
// brings kb KB into the GPU cache. By reading: the prefetch instruction does nothing on this chip (measured)
inline uint ahead(global const void *p, int kb) { uint8 a = 0; for (int i = 0; i < kb * 2; i++) a ^= intel_sub_group_block_read8((global const uint *)p + i * 128); return a.s0 ^ a.s1 ^ a.s2 ^ a.s3 ^ a.s4 ^ a.s5 ^ a.s6 ^ a.s7; }
#define LOOP __attribute__((opencl_unroll_hint(1)))      /* keep the code small: everything a layer visit runs has to fit in the 96 KB instruction cache */
// per layer, fp32: norms, queries, short-convolution taps; fp16: the small matrices
#define IN_NORM 0
#define ATTN_Q (3 * H)
#define MLP_Q (6 * H)
#define MLP_NORM (7 * H)
#define ATTN_CONV (8 * H)
#define MLP_CONV (12 * H)
#define MSG_Q (16 * H)
#define K_CONV (20 * H)
#define V_CONV (20 * H + 4096)
#define GATE_BIAS (20 * H + 8192)
#define SINK 0
#define KDYN (24 * H)
#define VDYN (56 * H)
#define ROUTER (88 * H)
#define DOWN (216 * H)
#define FG (728 * H)
#define RP (1240 * H)
// rows of the big matrix: q 3072, out gate 3072, relative 384, k 1024, v 1024
#define R_G 3072
#define R_R 6144
#define R_K 6528
#define R_V 7552
#define ROWS 8576
#define XIROW 2496                                /* bytes per token of 8-bit inputs with their scales: attention rows, experts, experts' second matrix */
#define XEROW 2368
#define XS 16.f                                   /* matrix inputs are stored divided by this, so that partial sums stay inside fp16 */
inline float th(float x) { return 1 - 2 / (1 + native_exp(2 * x)); }
// A 4-bit number becomes a half without a conversion (three moves on this GPU): its bits go to the top of the mantissa under the exponent of 16, which gives 16 + n
// for n = 0..15; the xor turns two's complement into n - 8 + 8. Weights are read as 16-bit words: word k, lane l, nibble j
#define NIB(w) (as_half4((ushort4)(((w) & (ushort4)0x3C0) ^ (ushort4)0x4E00)) - (half4)24)
#define LOW(w) (half8)(NIB((w) << (ushort4)6), NIB((w) << (ushort4)2))
#define HIGH(w) (half8)(NIB((w) >> (ushort4)2), NIB((w) >> (ushort4)6))
#define RW4(p) intel_sub_group_block_read_us4((global const ushort *)(p))
// Sums in fp16 are exact enough next to 4-bit weights, but only repeatable if every kernel adds in the same order: one chain through all columns
inline half chain(half8 a, half8 b, half s) { s = fma(a.s0, b.s0, s); s = fma(a.s1, b.s1, s); s = fma(a.s2, b.s2, s); s = fma(a.s3, b.s3, s); s = fma(a.s4, b.s4, s); s = fma(a.s5, b.s5, s); s = fma(a.s6, b.s6, s); return fma(a.s7, b.s7, s); }
#define TOTAL(a) sub_group_reduce_add(convert_float(a))
#define ZR(q, e) (float8)(sub_group_broadcast(z.s##q, e), sub_group_broadcast(z.s##q, e + 1), sub_group_broadcast(z.s##q, e + 2), sub_group_broadcast(z.s##q, e + 3), sub_group_broadcast(z.s##q, e + 4), sub_group_broadcast(z.s##q, e + 5), sub_group_broadcast(z.s##q, e + 6), sub_group_broadcast(z.s##q, e + 7))
inline float sum8(float8 v) { float4 a = v.lo + v.hi; float2 b = a.lo + a.hi; return b.x + b.y; }
inline half hsum8(half8 v) { half4 a = v.lo + v.hi; half2 b = a.lo + a.hi; return b.x + b.y; }
inline half dot8(half8 a, half8 b) { half s = a.s0 * b.s0; s = fma(a.s1, b.s1, s); s = fma(a.s2, b.s2, s); s = fma(a.s3, b.s3, s); s = fma(a.s4, b.s4, s); s = fma(a.s5, b.s5, s); s = fma(a.s6, b.s6, s); return fma(a.s7, b.s7, s); }
// sums over a work group of 18 sub-groups, each holding 128 of the H values
inline void wsum(local float *S, float *a, int n) {
  int s = get_sub_group_id(), l = L; for (int i = 0; i < n; i++) { float v = sub_group_reduce_add(a[i]); if (!l) S[s * 8 + i] = v; }
  barrier(CLK_LOCAL_MEM_FENCE); for (int i = 0; i < n; i++) a[i] = sub_group_reduce_add(S[l * 8 + i] + (l < 2 ? S[(16 + l) * 8 + i] : 0.f)); barrier(CLK_LOCAL_MEM_FENCE);
}
inline void softmax(float *a, int n) { float m = -1e30f, z = 0; for (int i = 0; i < n; i++) m = fmax(m, a[i]); for (int i = 0; i < n; i++) z += a[i] = exp((a[i] - m) / 48); for (int i = 0; i < n; i++) a[i] /= z; }
inline float inv(float ss) { return rsqrt(ss / H + 1e-6f); }
#ifndef BIG
// Loop gates: x <- (1 - tanh f) x + tanh(g) m, where f and g are low-rank (64) functions of both, normalised. Three kernels, because the small matrices
// are quick to multiply but slow to wait for: `pre`/`route` leave x and m in GX [gate][t][2][H], gate_down spreads the 64 rows over threads, gate_up applies
SG kernel void gate_down(global const half *HB, global const float *GX, global const float *GS, global float *GZ, int i0, int ni) {
  int r = get_group_id(0), i = i0 + get_group_id(1) % ni, t = get_group_id(1) / ni; global const half *d = HB + DOWN + (i * 64 + r) * 2 * H; global const float *x = GX + (i * MT + t) * 2 * H; float a = 0, b = 0;
  LOOP for (int c = 0; c < H; c += 256) { half8 u = RH8(d + c), v = RH8(d + c + 128), p = RH8(d + H + c), q = RH8(d + H + c + 128); a += sum8(F8(u) * RF8(x + c)) + sum8(F8(v) * RF8(x + c + 128)); b += sum8(F8(p) * RF8(x + H + c)) + sum8(F8(q) * RF8(x + H + c + 128)); }
  a = sub_group_reduce_add(a * GS[(i * MT + t) * 2] + b * GS[(i * MT + t) * 2 + 1]); if (!L) GZ[(i * MT + t) * 64 + r] = a;
}
// X (fp16, for rows16) and the same as 8-bit integers for rows4 at XI: word v * 16 + l of 128 columns has columns (v * 4 + b) * 16 + l; behind the row a scale per 48 columns, as the weights have
inline void rows_input(local float *S, global half *X, global char *XI, int s, float8 x) {
  int l = L, m = s / 6; WH8(X + s * 128, convert_half8(x)); float8 y = fabs(x); float4 z = fmax(y.lo, y.hi); z.lo = fmax(z.lo, z.hi); intel_sub_group_block_write((local uint *)(S + s * 16), as_uint(fmax(z.s0, z.s1))); barrier(CLK_LOCAL_MEM_FENCE);
  float b = 1e-9f; for (int k = 0; k < 6; k++) b = fmax(b, as_float(intel_sub_group_block_read((local const uint *)(S + (m * 6 + k) * 16)))); b /= 127; if (s % 6 == 0) intel_sub_group_block_write((global uint *)(XI + H + m * 64), as_uint(b));
  x = rint(x / b); intel_sub_group_block_write2((global uint *)(XI + s * 128), (uint2)(as_uint(convert_char4(x.lo)), as_uint(convert_char4(x.hi))));
}
// For the router as they are, for the experts as 8-bit integers in the order of the weights' bytes: column c * 256 + k * 64 + l * 4 + j is byte 32 k + 2 l + j / 2 of the
// low (j even) or high nibbles. A 32-bit lane of the GPU then holds columns with the same (column / 8) % 16: those share a scale, kept behind the row
inline void experts_input(local float *S, global half *X, global char *XE, int t, int s, float8 x) {
  int l = L, h = l >> 3; WH8(X + t * H + s * 128, convert_half8(x / XS)); float8 y = fabs(x), b = 1e-9f; global char *d = XE + t * XEROW + (s >> 1) * 256 + (s & 1) * 64 + (l & 1) * 128 + (l >> 2) * 2 + ((l >> 1) & 1);
#define MX(v) { float p = sub_group_reduce_max(h ? 0.f : y.s##v), q = sub_group_reduce_max(h ? y.s##v : 0.f); if (!l) { S[s * 16 + 2 * v] = p; S[s * 16 + 2 * v + 1] = q; } }
  MX(0) MX(1) MX(2) MX(3) MX(4) MX(5) MX(6) MX(7) barrier(CLK_LOCAL_MEM_FENCE); float m = 1e-9f; for (int k = 0; k < 18; k++) m = fmax(m, as_float(intel_sub_group_block_read((local const uint *)(S + k * 16)))); m /= 127; if (!s) ((global float *)(XE + t * XEROW + H))[l] = m;
#define PUT(v) { float z = sub_group_shuffle(m, 2 * v + h); d[(v >> 2) * 32 + (v & 3) * 8] = convert_char(rint(y.s##v / z)); }
  y = x; PUT(0) PUT(1) PUT(2) PUT(3) PUT(4) PUT(5) PUT(6) PUT(7)
}
// spread over all cores, 16 columns per thread: a single work group sits on one core and reads at only 14 GB/s
SG kernel void gate_up(global const half *HB, global float *GX, global const float *GZ, int i0, int ni) {
  int b = get_group_id(0), i = i0 + get_group_id(1) % ni, t = get_group_id(1) / ni; global const half *w = HB + FG + i * 128 * H + b * 1024; float4 z = as_float4(intel_sub_group_block_read4((global const uint *)(GZ + (i * MT + t) * 64))); float f = 0, g = 0;
#define UP(q, e) { float8 y = ZR(q, e); f += sum8(F8(RH8(w + (q * 16 + e) * 16)) * y); g += sum8(F8(RH8(w + 64 * H + (q * 16 + e) * 16)) * y); }
  UP(0, 0) UP(0, 8) UP(1, 0) UP(1, 8) UP(2, 0) UP(2, 8) UP(3, 0) UP(3, 8)
  global float *x = GX + (i * MT + t) * 2 * H + b * 16; intel_sub_group_block_write((global uint *)x, as_uint((1 - th(f)) * RF1(x) + th(g) * RF1(x + H)));
}
#endif
#ifdef BIG
// the same for large batches, four rows for four tokens per thread: the inputs of 128 tokens do not fit in the cache together, so read them a quarter as often. Same order of sums
#define ALL(i, n) __attribute__((opencl_unroll_hint(n))) for (int i = 0; i < n; i++)
SG kernel void gate_down4(global const half *HB, global const float *GX, global const float *GS, global float *GZ, int i0, int ni) {
  int r = get_group_id(0) * 4, i = i0 + get_group_id(1) % ni, t = get_group_id(1) / ni * 4; float o[2][16];
  ALL(h, 2) { global const half *d = HB + DOWN + ((i * 64 + r) * 2 + h) * H; global const float *x = GX + ((i * MT + t) * 2 + h) * H; float a[16]; ALL(k, 16) a[k] = 0;
    LOOP for (int c = 0; c < H; c += 256) { float p[16]; { half8 u[4]; float8 v[4]; ALL(k, 4) u[k] = RH8(d + k * 2 * H + c); ALL(k, 4) v[k] = RF8(x + k * 2 * H + c); ALL(k, 16) p[k] = sum8(F8(u[k >> 2]) * v[k & 3]); }
      { half8 u[4]; float8 v[4]; ALL(k, 4) u[k] = RH8(d + k * 2 * H + c + 128); ALL(k, 4) v[k] = RF8(x + k * 2 * H + c + 128); ALL(k, 16) a[k] += p[k] + sum8(F8(u[k >> 2]) * v[k & 3]); } }
    ALL(k, 16) o[h][k] = a[k]; }
  ALL(k, 16) { int j = i * MT + t + (k & 3); float a = sub_group_reduce_add(o[0][k] * GS[j * 2] + o[1][k] * GS[j * 2 + 1]); if (!L) GZ[j * 64 + r + (k >> 2)] = a; }
}
SG kernel void gate_up4(global const half *HB, global float *GX, global const float *GZ, int i0, int ni) {
  int b = get_group_id(0), i = i0 + get_group_id(1) % ni, t = get_group_id(1) / ni * 4; global const half *w = HB + FG + i * 128 * H + b * 1024; float4 z4[4]; float f[4] = {0, 0, 0, 0}, g[4] = {0, 0, 0, 0}; ALL(k, 4) z4[k] = as_float4(intel_sub_group_block_read4((global const uint *)(GZ + (i * MT + t + k) * 64)));
#define UP4(q, e) { float8 u = F8(RH8(w + (q * 16 + e) * 16)), v = F8(RH8(w + 64 * H + (q * 16 + e) * 16)); ALL(k, 4) { float4 z = z4[k]; float8 y = ZR(q, e); f[k] += sum8(u * y); g[k] += sum8(v * y); } }
  UP4(0, 0) UP4(0, 8) UP4(1, 0) UP4(1, 8) UP4(2, 0) UP4(2, 8) UP4(3, 0) UP4(3, 8)
  ALL(k, 4) { global float *x = GX + (i * MT + t + k) * 2 * H + b * 16; intel_sub_group_block_write((global uint *)x, as_uint((1 - th(f[k])) * RF1(x) + th(g[k]) * RF1(x + H))); }
}
#endif
#ifndef BIG
SG kernel void gate_norm(global const float *FB, global const float *GX, global char *XI, global half *X, global char *XE, int i0, int ni, int full, local float *S) {
  int i = i0 + get_group_id(1) % ni, t = get_group_id(1) / ni, s = get_sub_group_id(); float8 x = RF8(GX + (i * MT + t) * 2 * H + s * 128); float a[1] = {sum8(x * x)}; wsum(S, a, 1); x *= inv(a[0]) * RF8(FB + (i == 3 ? MLP_NORM : IN_NORM + (full ? i : 0) * H) + s * 128);
  if (i == 3) experts_input(S, X, XE, t, s, x); else rows_input(S, X + (i * MT + t) * H, XI + (i * MT + t) * XIROW, s, x / XS);
}
inline void to_gate(global float *GX, global float *GS, int i, int t, int s, float8 x, float8 m, local float *S) {
  global float *g = GX + (i * MT + t) * 2 * H + s * 128; WF8(g, x); WF8(g + H, m); float a[2] = {sum8(x * x), sum8(m * m)}; wsum(S, a, 2); if (!s && L < 2) GS[(i * MT + t) * 2 + L] = inv(a[L]);
}
#define ST(i) ((i) * MT * H + t * H + s * 128)
// asks for small data the next kernels need while a big one keeps the memory busy anyway
SG kernel void fetch(global const float *HN, global const float *FB, global const half *HB, global const half *KC, global const half *VC, global const int *U, int4 blk, int4 cfg, int cap, int what, global int *no) {
  uint z = 0;
  int g = get_group_id(0), T = U[0], q = U[1] + T;
  if (what == 0) { if (g < 27) z = ahead((global const char *)FB + g * 8192, 8); else { int id[8] = {blk.x, blk.y, blk.z, blk.w, cfg.y, cfg.z, cfg.w, cfg.y}, j = g - 27; if (j < 7 && T <= 8) for (int t = 0; t < T; t++) z ^= ahead(HN + (id[j] * MT + t) * H, 9); } }
  else { if (g < 4) z = ahead(HB + RP + g * 4096, 8); else { int j = g - 4, h = j & 7, b = j >> 4; global const uchar *p = (global const uchar *)(j & 8 ? VC : KC) + (h * (cap / 16) + b * 4) * KVB; if (b * 64 < min(q, 256)) z = ahead(p, 8); } }
  if (z == 0x12345678 && q < 0) no[0] = 1;
}
SG kernel void start(global const float *IN, global float *HS, global float *HN, local float *S) {
  int t = get_group_id(1), s = get_sub_group_id(); float8 x = RF8(IN + t * H + s * 128); float a[1] = {sum8(x * x)}; wsum(S, a, 1); WF8(HS + t * H + s * 128, x); WF8(HN + t * H + s * 128, x * inv(a[0]));
}
// residual attention, loop gates and norms -> matrix inputs X [query|key|value][t][H].  cfg = blocks before this visit, source state, message states 0 and 1
SG kernel void pre(global const float *HN, global const float *FB, global char *XI, global half *X, global float *GX, global float *GS, int4 blk, int4 cfg, int full, int loop, local float *S) {
  int ni = full || loop ? 3 : 1, i = get_group_id(1) % ni, t = get_group_id(1) / ni, s = get_sub_group_id(), n = cfg.x + 1, id[5] = {blk.x, blk.y, blk.z, blk.w, 0}; id[cfg.x] = cfg.y; float a[8], b[2];
  float8 q = RF8(FB + ATTN_Q + (full ? i : 0) * H + s * 128); for (int k = 0; k < n; k++) a[k] = sum8(RF8(HN + ST(id[k])) * q);
  if (loop) { q = RF8(FB + MSG_Q + i * H + s * 128); a[n] = sum8(RF8(HN + ST(cfg.z)) * q); a[n + 1] = sum8(RF8(HN + ST(cfg.w)) * q); }
  wsum(S, a, n + 2 * loop); if (loop) { b[0] = a[n]; b[1] = a[n + 1]; softmax(b, 2); } softmax(a, n);
  float8 x = 0; for (int k = 0; k < n; k++) x += a[k] * RF8(HN + ST(id[k]));
  if (loop) { to_gate(GX, GS, i, t, s, x, b[0] * RF8(HN + ST(cfg.z)) + b[1] * RF8(HN + ST(cfg.w)), S); return; }
  a[0] = sum8(x * x); wsum(S, a, 1); rows_input(S, X + (i * MT + t) * H, XI + (i * MT + t) * XIROW, s, x * inv(a[0]) / XS * RF8(FB + IN_NORM + (full ? i : 0) * H + s * 128));
}
#endif
// Y [t][step] = X W' for INT4 rows with a scale per 48 columns (lane l over 3 blocks of 256): per 4 rows blocks of 4 x 128 bytes, then 4 x cols / 48 scales.
#define NIBZ(w, z) (NIB(w) * (half4)(z))
#define ROWS4(N, CV) { half a[4][N]; for (int r = 0; r < 4; r++) for (int j = 0; j < N; j++) a[r][j] = 0; \
  LOOP for (int m = 0; m < cols / 768; m++) { half z[4]; for (int r = 0; r < 4; r++) z[r] = RH1(sc + r * (cols / 48) + m * 16); \
    LOOP for (int c = m * 768; c < m * 768 + 768; c += 256) { ushort4 u[4]; half8 w[4]; for (int r = 0; r < 4; r++) u[r] = RW4(W + c * 2 + r * 128); \
      for (int r = 0; r < 4; r++) w[r] = (half8)(NIBZ(u[r] << (ushort4)6, z[r]), NIBZ(u[r] << (ushort4)2, z[r])); for (int j = 0; j < N; j++) { half8 x = RH8(x0 + (t + j) * cols + c); for (int r = 0; r < 4; r++) a[r][j] = chain(w[r], x, a[r][j]); } \
      for (int r = 0; r < 4; r++) w[r] = (half8)(NIBZ(u[r] >> (ushort4)2, z[r]), NIBZ(u[r] >> (ushort4)6, z[r])); for (int j = 0; j < N; j++) { half8 x = RH8(x0 + (t + j) * cols + c + 128); for (int r = 0; r < 4; r++) a[r][j] = chain(w[r], x, a[r][j]); } } } \
  for (int j = 0; j < N; j++) for (int r = 0; r < 4; r++) { float v = TOTAL(a[r][j]); if (!L) Y[(t + j) * step + row + r] = CV(v); } }
#define BATCHES(f, CV) f(1, CV) f(2, CV) f(3, CV) f(4, CV) f(6, CV) f(8, CV)
#define MANY int n_ = get_num_groups(1), k_ = get_group_id(0) + get_group_id(1) * get_num_groups(0), g = k_ / n_, t = k_ % n_ * 8, left = U[0] - t;      /* threads next to each other: the same rows, other tokens */
#define CASES(CV) if (left == 1) ROWS4(1, CV) else if (left == 2) ROWS4(2, CV) else if (left <= 4) ROWS4(4, CV) else ROWS4(8, CV)
// ---- INT4 weights times 8-bit inputs, with the GPU's 4-way integer dot product. Sums are exact, so the order of additions and the batch size cannot matter.
// Weights come in blocks of 128 bytes per row (256 columns; 2 x 16 32-bit lanes). What limits these kernels is waiting for memory, so each asks for the weights of a step
// and for as many tokens' inputs as registers allow in one go, and only then calculates
int __builtin_IB_dp4a_ss(int c, int a, int b) __attribute__((const));
#define DOT(s, a, b) s = __builtin_IB_dp4a_ss(s, as_int(a), as_int(b));      /* s + the 4 products of bytes */
#define RU2(p) intel_sub_group_block_read2((global const uint *)(p))
#define RU4(p) intel_sub_group_block_read4((global const uint *)(p))
#define UNPACK(R) for (int i = 0; i < R; i++) { w[i] = u[i] << 4 & 0xF0F0F0F0; u[i] &= 0xF0F0F0F0; }      /* low and high nibbles as bytes, times 16 */
#define DOTS(R, A, B) for (int j = A; j < B; j++) { for (int i = 0; i < R; i++) DOT(a[i][j], w[i].s0, x[j - A].s0) for (int i = 0; i < R; i++) DOT(a[i][j], w[i].s1, x[j - A].s1) for (int i = 0; i < R; i++) DOT(a[i][j], u[i].s0, x[j - A].s2) for (int i = 0; i < R; i++) DOT(a[i][j], u[i].s1, x[j - A].s3) }
#define ALSO(R, X, A, B) { uint4 x[B - A]; for (int j = A; j < B; j++) x[j - A] = X(j); DOTS(R, A, B) }
// a[i][j] += rows h.. h + R - 1, blocks c0.. c1 - 1, times the inputs X(j) of the first N0 tokens; MORE: ALSO() for the others
#define TIMES(R, h, c0, c1, X, N0, MORE) LOOP for (int c = c0; c < c1; c++) { uint2 u[R], w[R]; for (int i = 0; i < R; i++) u[i] = RU2(W + c * 512 + (h + i) * 128); uint4 x[N0]; for (int j = 0; j < N0; j++) x[j] = X(j); UNPACK(R) DOTS(R, 0, N0) MORE }
#define ZERO(R, N) for (int i = 0; i < R; i++) for (int j = 0; j < N; j++) a[i][j] = 0;
// query, gate, distance, key and value rows
#define IN4 int row = g * 4; global const uchar *W = W0 + (long)g * 4992; global const half *sc = (global const half *)(W + 4 * I); global const char *x0 = X + (multi && row >= R_K ? (row >= R_V ? 2 : 1) * MT * XIROW : 0);
#define XR(j) RU4(x0 + (t + j) * XIROW + c * 256)
// Y [t][ROWS] = X W' for R of the 4 rows and N tokens: integer sums over the 48 columns of a scale, then fp32
#define ROWS8(N, R, h, N0, MORE) { float f[R][N]; for (int i = 0; i < R; i++) for (int j = 0; j < N; j++) f[i][j] = 0; \
  LOOP for (int m = 0; m < 3; m++) { int a[R][N]; ZERO(R, N) TIMES(R, h, m * 3, m * 3 + 3, XR, N0, MORE) \
    float z[R]; for (int i = 0; i < R; i++) z[i] = convert_float(RH1(sc + (h + i) * 48 + m * 16)) / 16; for (int j = 0; j < N; j++) { float y = RF1(x0 + (t + j) * XIROW + H + m * 64); for (int i = 0; i < R; i++) f[i][j] += convert_float(a[i][j]) * (z[i] * y); } } \
  for (int j = 0; j < N; j++) for (int i = 0; i < R; i++) { float v = sub_group_reduce_add(f[i][j]); if (!L) Y[(t + j) * ROWS + row + h + i] = v; } }
#define ROWS4A global const uchar *W0, global const char *X, global float *Y, global const int *U, int multi
#ifdef BIG
SG kernel void rows4m(ROWS4A) { MANY IN4 if (left <= 4) ROWS8(4, 4, 0, 4, ) else ROWS8(8, 4, 0, 4, ALSO(4, XR, 4, 8)) }
#else
#define ONE int g = get_group_id(0), t = 0; IN4
SG kernel void rows4_1(ROWS4A) { ONE ROWS8(1, 4, 0, 1, ) }
SG kernel void rows4_2(ROWS4A) { ONE ROWS8(2, 4, 0, 2, ) }
SG kernel void rows4_3(ROWS4A) { ONE ROWS8(3, 4, 0, 2, ALSO(4, XR, 2, 3)) }
SG kernel void rows4_4(ROWS4A) { ONE ROWS8(4, 4, 0, 2, ALSO(4, XR, 2, 4)) }
SG kernel void rows4_6(ROWS4A) { ONE ROWS8(6, 2, 0, 3, ALSO(2, XR, 3, 6)) ROWS8(6, 2, 2, 3, ALSO(2, XR, 3, 6)) }
SG kernel void rows4_8(ROWS4A) { ONE ROWS8(8, 2, 0, 4, ALSO(2, XR, 4, 8)) ROWS8(8, 2, 2, 4, ALSO(2, XR, 4, 8)) }
#endif
#ifndef BIG
// output rows: 3072 columns
#define OUT4 const int cols = 3072, step = H; int row = g * 4; global const uchar *W = W0 + 10702848 + (long)g * 6656; global const half *sc = (global const half *)(W + 6144), *x0 = X;
SG kernel void out4(global const uchar *W0, global const half *X, global float *Y, global const int *U) { MANY OUT4 CASES() }
#define OUT4N(N, CV) SG kernel void out4_##N(global const uchar *W0, global const half *X, global float *Y, global const int *U) { int g = get_group_id(0), t = 0; OUT4 ROWS4(N, CV) }
BATCHES(OUT4N, )
// output layer
#define LOG4 const int cols = H, step = NVR; int row = g * 4; global const uchar *W = W0 + (long)g * 4992; global const half *sc = (global const half *)(W + 4 * I), *x0 = X + U[3] * H; Y += U[2] * NVR;
#define LOG4N(N, CV) SG kernel void log4_##N(global const uchar *W0, global const half *X, global half *Y, global const int *U) { int g = get_group_id(0), t = 0; LOG4 ROWS4(N, CV) }
BATCHES(LOG4N, convert_half)
// fp16 rows: sink scores (24) from the query input, dynamic taps for keys and values (32 each, global layers only)
SG kernel void rows16(global const half *HB, global const half *X, global float *Y) {
  int r = get_group_id(0), t = get_group_id(1); global const half *w = HB + r * H, *x = X + ((r < 24 ? 0 : r < 56 ? 1 : 2) * MT + t) * H; float a = 0;
  LOOP for (int c = 0; c < H; c += 256) { half8 u = RH8(w + c), v = RH8(w + c + 128); a += sum8(F8(u) * F8(RH8(x + c))) + sum8(F8(v) * F8(RH8(x + c + 128))); } a = sub_group_reduce_add(a) * XS; if (!L) Y[t * 88 + r] = a;
}
// causal 4-tap convolution input at lag j: this batch, or the ring of earlier inputs. Both rounded to fp16, so that a token comes out the same to the bit
// however tokens are grouped into batches
#define PAST(Y_, ystep, R_, w, j) (t >= j ? F8(convert_half8(RF8(Y_ + (t - j) * (ystep)))) : pos + t >= j ? F8(RH8(R_ + ((pos + t - j) & (RR - 1)) * (w))) : (float8)0)
// A vector of 128 in 8 bits: bytes and one scale. Lane l packs its columns into words l and 16 + l
/* KVB bytes per block of 16 positions: 32 x 16 x 4 (keys) or 4 x 16 x 32 (values), then 16 scales */
inline float scale8(float8 x) { float8 y = fabs(x); float4 a = fmax(y.lo, y.hi); a.lo = fmax(a.lo, a.hi); return sub_group_reduce_max(fmax(a.s0, a.s1)) / 127 + 1e-12f; }
// per token 64 pieces: 24 queries, 8 keys, 8 values, 24 rows of the distance bias
SG kernel void qkv(global const float *Y, global const float *SK, global const float *FB, global const half *HB, global half *Q, global half *KR, global half *VR, global half *KC, global half *VC, global float *B, global const int *U, int full, int cap) {
  int j = get_group_id(0), t = get_group_id(1), pos = U[1], p = pos + t, l = L; global const float *y = Y + t * ROWS;
  float tau = full && p >= FLOOR ? 1 + .1f * log((p + 1) / (float)FLOOR) : 1.f;      // global layers sharpen their attention in long contexts
  if (j < 24) { float8 q = RF8(y + j * 128); float n = sub_group_reduce_add(sum8(q * q)); q *= fmin(1.f, 22.627417f * rsqrt(n + 1e-9f)) * tau; float b = scale8(q); char8 y8 = convert_char8(rint(q / b)); global uint *d = (global uint *)(Q + (t * 24 + j) * 128); intel_sub_group_block_write2(d, (uint2)(as_uint(y8.lo), as_uint(y8.hi))); intel_sub_group_block_write(d + 32, as_uint(b)); }
  else if (j < 40) { int v = j >= 32, h = (j - 24) & 7, o = (v ? R_V : R_K) + h * 128; global const float *Y0 = Y + o, *tap = FB + (v ? V_CONV : K_CONV) + h * 128; global half *R = (v ? VR : KR) + h * 128; float8 x = RF8(y + o), z = x;
    LOOP for (int k = 0; k < 4; k++) { float8 a = RF8(tap + k * 1024); if (full) a += SK[t * 88 + (v ? 56 : 24) + h * 4 + k]; z += a * PAST(Y0, ROWS, R, 1024, k); }
    WH8(R + (p & (RR - 1)) * 1024, convert_half8(x)); z *= full ? 1 / 3.f : 0.4472135955f; float n = sub_group_reduce_add(sum8(z * z)); int c = p % cap;
    global uchar *D = (global uchar *)(v ? VC : KC) + (h * (cap / 16) + c / 16) * KVB; int p16 = c & 15; z *= v ? rsqrt(n / 128 + 1e-12f) : fmin(1.f, 22.627417f * rsqrt(n + 1e-9f)); float b = scale8(z); char8 y8 = convert_char8(rint(z / b)); if (!l) ((global float *)(D + 2048))[p16] = b;
    if (v) { uchar8 u = as_uchar8(y8); D += p16 * 32; intel_sub_group_block_write_uc2(D, u.s01); intel_sub_group_block_write_uc2(D + 512, u.s23); intel_sub_group_block_write_uc2(D + 1024, u.s45); intel_sub_group_block_write_uc2(D + 1536, u.s67); }
    else { global uint *d = (global uint *)D + l * 16 + p16; d[0] = as_uint(y8.lo); d[256] = as_uint(y8.hi); } }
  else { int h = j - 40; float r = RF1(y + R_R + h * 16); r *= fmin(1.f, 8 * rsqrt(sub_group_reduce_add(r * r) + 1e-9f)) * tau; float rb[16];
#define RB(k) rb[k] = sub_group_broadcast(r, k);
    RB(0) RB(1) RB(2) RB(3) RB(4) RB(5) RB(6) RB(7) RB(8) RB(9) RB(10) RB(11) RB(12) RB(13) RB(14) RB(15)
    for (int c = max(0, 1023 - p) & ~127; c < 1024; c += 128) { float8 a = 0; for (int k = 0; k < 16; k++) a += rb[k] * F8(RH8(HB + RP + k * 1024 + c)); WF8(B + (t * 24 + h) * 1056 + 16 + c, a); } }
}
#endif
// Attention: one key head and its three query heads. Keys are stored [block of 16 positions][128][16], values [block][4 x 32 columns][16][32], both in 8 bits with a scale per position behind the block. The sums run over 16 strands of blocks (block
// number mod 16), and the strands are added in order, so that the result is the same to the bit whatever the batch size
#ifdef BIG
#define STRAND(lo, k) ((lo) / 16 + (((k) - (lo) / 16) & 15))
#define KQ(k, z, c, e) convert_float(mad(k.s7, sub_group_broadcast(z.s##c, e + 7), mad(k.s6, sub_group_broadcast(z.s##c, e + 6), mad(k.s5, sub_group_broadcast(z.s##c, e + 5), mad(k.s4, sub_group_broadcast(z.s##c, e + 4), mad(k.s3, sub_group_broadcast(z.s##c, e + 3), mad(k.s2, sub_group_broadcast(z.s##c, e + 2), mad(k.s1, sub_group_broadcast(z.s##c, e + 1), k.s0 * sub_group_broadcast(z.s##c, e)))))))))
#define ATT_ARGS global const half *Q, global const half *KC, global const half *VC, global const float *B, global const float *SK, global const float *Y, global half *O, global const int *U, int full, int cap, local float *S
#define QS(i) RF1((global const float *)(Q + (i) * 128) + 32)
#define KS(P) as_float(intel_sub_group_block_read((global const uint *)((P) + 2048)))
#define SCORE(a, i, q, lo, b) { int at = 1039 - (q) + (b) * 16, p = (b) * 16 + l; float e = -40; if (at >= 0) e += RF1(B + (i) * 1056 + min(at, 1039)); a = (p < (lo) || p > (q) ? 0.f : 1.f) * native_exp(mad(a, 0.08838834764f, e)); }
// one token: 16 threads, a strand each. All keys of a block are requested before any is used: waiting for them one by one took most of the time
#define V4(i, h, x, y) { float8 f = convert_float8(as_char8(v[i])); for (int j = 0; j < 3; j++) { float w = sub_group_broadcast(a[j], (h) * 4); o[j].s##x += w * f.s0; o[j].s##y += w * f.s1; w = sub_group_broadcast(a[j], (h) * 4 + 1); o[j].s##x += w * f.s2; o[j].s##y += w * f.s3; w = sub_group_broadcast(a[j], (h) * 4 + 2); o[j].s##x += w * f.s4; o[j].s##y += w * f.s5; w = sub_group_broadcast(a[j], (h) * 4 + 3); o[j].s##x += w * f.s6; o[j].s##y += w * f.s7; } }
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
SG kernel void attn4(ATT_ARGS) {
  int n = get_num_groups(1) / 8, g = get_group_id(1) / n, t = get_group_id(1) % n * 4, s = get_sub_group_id(), l = L, q = U[1] + t, lo = full ? 0 : max(0, q - 1023);
  float2 sum[12]; float z[3]; for (int j = 0; j < 12; j++) sum[j] = 0; for (int j = 0; j < 3; j++) z[j] = exp(SK[(t + s) * 88 + g * 3 + j] - 40); global const uchar *K0 = (global const uchar *)KC + g * (cap / 16) * KVB, *V0 = (global const uchar *)VC + g * (cap / 16) * KVB; int last = (q + 3) / 16;
  LOOP for (int k = 0; k < 16; k++) { float2 o[12]; float w[3] = {0, 0, 0}; for (int j = 0; j < 12; j++) o[j] = 0;
    LOOP for (int b = STRAND(lo, k); b <= last; b += 64) { int d = b + s * 16, ph = d % (cap / 16) * KVB, n8[12]; float a[12]; for (int j = 0; j < 12; j++) { n8[j] = 0; a[j] = 0; }
      if (d <= last) { LOOP for (int c = 0; c < 2; c++) { uint z4[12]; for (int j = 0; j < 12; j++) z4[j] = intel_sub_group_block_read((global const uint *)(Q + ((t + j / 3) * 24 + g * 3 + j % 3) * 128) + c * 16); uint8 k4[2]; for (int i = 0; i < 2; i++) k4[i] = intel_sub_group_block_read8((global const uint *)(K0 + ph + c * 1024 + i * 512));
#define K9(i) for (int j = 0; j < 12; j++) { DOT(n8[j], k4[i].s0, sub_group_broadcast(z4[j], i * 8)) DOT(n8[j], k4[i].s1, sub_group_broadcast(z4[j], i * 8 + 1)) DOT(n8[j], k4[i].s2, sub_group_broadcast(z4[j], i * 8 + 2)) DOT(n8[j], k4[i].s3, sub_group_broadcast(z4[j], i * 8 + 3)) DOT(n8[j], k4[i].s4, sub_group_broadcast(z4[j], i * 8 + 4)) DOT(n8[j], k4[i].s5, sub_group_broadcast(z4[j], i * 8 + 5)) DOT(n8[j], k4[i].s6, sub_group_broadcast(z4[j], i * 8 + 6)) DOT(n8[j], k4[i].s7, sub_group_broadcast(z4[j], i * 8 + 7)) }
          K9(0) K9(1) }
        float ks = KS(K0 + ph); for (int j = 0; j < 12; j++) a[j] = convert_float(n8[j]) * (ks * QS((t + j / 3) * 24 + g * 3 + j % 3)); }
      for (int u = 0; u < 4; u++) { int at = 1039 - q - u + d * 16, p = d * 16 + l - q - u; float m = p > 0 || (!full && p < -1023) ? 0.f : 1.f, e[3] = {-40, -40, -40}; if (at >= 0) { global const float *R = B + ((t + u) * 24 + g * 3) * 1056 + min(at, 1039); for (int j = 0; j < 3; j++) e[j] += RF1(R + j * 1056); }
        for (int j = 0; j < 3; j++) a[u * 3 + j] = m * native_exp(mad(a[u * 3 + j], 0.08838834764f, e[j])); } intel_sub_group_block_write8((local uint *)(S + s * 192), as_uint8((float8)(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]))); intel_sub_group_block_write4((local uint *)(S + s * 192 + 128), as_uint4((float4)(a[8], a[9], a[10], a[11]))); barrier(CLK_LOCAL_MEM_FENCE);
      LOOP for (int m = 0; m < 4 && b + m * 16 <= last; m++) { float8 y8 = as_float8(intel_sub_group_block_read8((local const uint *)(S + m * 192))); float4 y4 = as_float4(intel_sub_group_block_read4((local const uint *)(S + m * 192 + 128))); float x[12] = {y8.s0, y8.s1, y8.s2, y8.s3, y8.s4, y8.s5, y8.s6, y8.s7, y4.s0, y4.s1, y4.s2, y4.s3};
        for (int j = 0; j < 3; j++) w[j] += x[s * 3 + j]; global const uchar *V = V0 + (b + m * 16) % (cap / 16) * KVB; float vs = KS(V); for (int j = 0; j < 12; j++) x[j] *= vs; V += s * 512; uchar8 v[4]; for (int i = 0; i < 4; i++) v[i] = intel_sub_group_block_read_uc8(V + i * 128);
#define V2(i, e, f) { float2 y = convert_float2(as_char2(v[i].s##f)); for (int j = 0; j < 12; j++) o[j] += sub_group_broadcast(x[j], i * 4 + e) * y; }
        V2(0, 0, 01) V2(0, 1, 23) V2(0, 2, 45) V2(0, 3, 67) V2(1, 0, 01) V2(1, 1, 23) V2(1, 2, 45) V2(1, 3, 67) V2(2, 0, 01) V2(2, 1, 23) V2(2, 2, 45) V2(2, 3, 67) V2(3, 0, 01) V2(3, 1, 23) V2(3, 2, 45) V2(3, 3, 67) } barrier(CLK_LOCAL_MEM_FENCE); }
    for (int j = 0; j < 12; j++) sum[j] += o[j]; for (int j = 0; j < 3; j++) z[j] += sub_group_reduce_add(w[j]); }
  if (l < 3) S[s * 3 + l] = 1 / z[l]; barrier(CLK_LOCAL_MEM_FENCE);
  for (int j = 0; j < 12; j++) { int u = t + j / 3, d = (g * 3 + j % 3) * 128 + s * 32; float2 y = as_float2(intel_sub_group_block_read2((global const uint *)(Y + u * ROWS + R_G + d))); intel_sub_group_block_write_us2((global ushort *)(O + u * 3072 + d), as_ushort2(convert_half2(sum[j] * (S[j] / (1 + exp(-y)))))); }
}
#endif
#ifndef BIG
// attention output -> residual part, then the expert input
SG kernel void route(global const float *HS, global const float *HN, global const float *FB, global const float *AY, global half *AR, global float *PART, global half *X, global char *XE, global float *GX, global float *GS, global const int *U, int4 blk, int4 cfg, int bound, int loop, local float *S) {
  int t = get_group_id(1), s = get_sub_group_id(), l = L, pos = U[1], n = cfg.x, id[5] = {blk.x, blk.y, blk.z, blk.w, 0}; float a[8], b[2]; if (bound) id[n++] = cfg.y;
  float8 x = RF8(AY + t * H + s * 128), part = x; global const float *Y0 = AY + s * 128; global half *R = AR + s * 128; for (int k = 0; k < 4; k++) part += RF8(FB + ATTN_CONV + k * H + s * 128) * PAST(Y0, H, R, H, k);
  WH8(R + ((pos + t) & (RR - 1)) * H, convert_half8(x)); part *= 0.4472135955f; if (!bound) part += RF8(HS + ST(cfg.y)); WF8(PART + t * H + s * 128, part);
  float8 q = RF8(FB + MLP_Q + s * 128); for (int k = 0; k < n; k++) a[k] = sum8(RF8(HN + ST(id[k])) * q); a[n] = sum8(part * q); a[n + 1] = sum8(part * part);
  if (loop) { q = RF8(FB + MSG_Q + 3 * H + s * 128); a[n + 2] = sum8(RF8(HN + ST(cfg.z)) * q); a[n + 3] = sum8(RF8(HN + ST(cfg.w)) * q); }
  wsum(S, a, n + 2 + 2 * loop); if (loop) { b[0] = a[n + 2]; b[1] = a[n + 3]; softmax(b, 2); } float pn = inv(a[n + 1]); a[n] *= pn; softmax(a, n + 1);
  x = a[n] * pn * part; for (int k = 0; k < n; k++) x += a[k] * RF8(HN + ST(id[k]));
  if (loop) { to_gate(GX, GS, 3, t, s, x, b[0] * RF8(HN + ST(cfg.z)) + b[1] * RF8(HN + ST(cfg.w)), S); return; }
  a[0] = sum8(x * x); wsum(S, a, 1); experts_input(S, X, XE, t, s, x * inv(a[0]) * RF8(FB + MLP_NORM + s * 128));
}
SG kernel void router(global const half *HB, global const half *X, global float *RO) {
  int r = get_group_id(0), t = get_group_id(1); global const half *w = HB + ROUTER + r * H, *x = X + t * H; float a = 0; LOOP for (int c = 0; c < H; c += 256) { half8 u = RH8(w + c), v = RH8(w + c + 128); a += sum8(F8(u) * F8(RH8(x + c))) + sum8(F8(v) * F8(RH8(x + c + 128))); }
  a = sub_group_reduce_add(a) * XS; if (!L) RO[t * 128 + r] = a;
}
// the 8 experts of each token and their weights
SG kernel void pick(global const float *RO, global const float *FB, global int *ID, global float *WT, global int *P, global const int *U) {
  int t = get_group_id(1), l = L;
  float8 p = RF8(RO + t * 128);
  p = 1 / (1 + native_exp(-p)); float8 c = p + RF8(FB + GATE_BIAS); float w[8], z = 0; int ex[8];
  LOOP for (int k = 0; k < 8; k++) { float m = fmax(fmax(fmax(c.s0, c.s1), fmax(c.s2, c.s3)), fmax(fmax(c.s4, c.s5), fmax(c.s6, c.s7))), m1 = sub_group_reduce_max(m); int at = 9999; float v = 0;
#define FI(q) if (c.s##q == m1 && at == 9999) at = q * 16 + l;
    FI(0) FI(1) FI(2) FI(3) FI(4) FI(5) FI(6) FI(7) int g = sub_group_reduce_min(at); if (g % 16 == l) switch (g / 16) {
#define TK(q) case q: v = p.s##q; c.s##q = -1e30f; break;
      TK(0) TK(1) TK(2) TK(3) TK(4) TK(5) TK(6) TK(7) } ex[k] = g; w[k] = sub_group_reduce_add(v); z += w[k]; }
  if (!l) for (int k = 0; k < 8; k++) { ID[t * 8 + k] = ex[k]; WT[t * 8 + k] = w[k] * 8 / z; }
  if (!l && U[0] == 1) { P[0] = 8; P[1] = P[2] = 0; for (int k = 0; k < 8; k++) { P[8 + 3 * k] = ex[k]; P[9 + 3 * k] = k; P[10 + 3 * k] = 1; P[400 + k] = k; } }      // one token: no need for plan()
}
// (token, choice) pairs grouped by expert. P: [0] experts, [1] [2] work counters, [8 + 3e] expert, first pair, pairs; [400..] the pairs
// the same for large batches by counting: the order of an expert's pairs is left to chance, which changes nothing (whole numbers, and every pair has its own output)
SG kernel void plan_many(global const int *ID, global int *P, global const int *U, local int *S) {      // S: 128 counts, 128 offsets, 2 x 8 sums
  int n = U[0] * 8, s = get_sub_group_id(), l = L, me = s * 16 + l, id[2], at[2]; if (s < 8) S[me] = 0; barrier(CLK_LOCAL_MEM_FENCE);
  for (int h = 0; h < 2; h++) { int j = me + h * (int)get_local_size(0); id[h] = j < n ? ID[j] : -1; if (j < n) at[h] = atomic_inc((local volatile int *)S + id[h]); } barrier(CLK_LOCAL_MEM_FENCE);
  int v = s < 8 ? S[me] : 0, a = sub_group_reduce_add(v), b = sub_group_reduce_add((int)(v > 0)); if (s < 8 && !l) { S[256 + s] = a; S[264 + s] = b; } barrier(CLK_LOCAL_MEM_FENCE);
  if (s < 8) { int o = sub_group_scan_exclusive_add(v), u = sub_group_scan_exclusive_add((int)(v > 0)), all = 0; for (int k = 0; k < 8; k++) { int y = S[264 + k]; all += y; if (k < s) { o += S[256 + k]; u += y; } }
    S[128 + me] = o; if (v) { P[8 + 3 * u] = me; P[9 + 3 * u] = o; P[10 + 3 * u] = v; } if (!me) { P[0] = all; P[1] = P[2] = 0; } }
  barrier(CLK_LOCAL_MEM_FENCE); for (int h = 0; h < 2; h++) if (id[h] >= 0) P[400 + S[128 + id[h]] + at[h]] = me + h * (int)get_local_size(0);
}
SG kernel void plan(global const int *ID, global int *P, global const int *U, local volatile uint *seen) {
  int n = U[0] * 8, s = get_sub_group_id(), me = s * 16 + L; if (!s && L < 4) seen[L] = 0; barrier(CLK_LOCAL_MEM_FENCE);
  int id = me < n ? ID[me] : 999, below = 0, same = 0, before = 0; if (me < n) atomic_or(seen + (id >> 5), 1u << (id & 31)); barrier(CLK_LOCAL_MEM_FENCE);
  LOOP for (int b = 0; b < n; b += 16) { int v = as_int(intel_sub_group_block_read((global const uint *)(ID + b))); if (b + 16 > n) v = b + L < n ? v : 1000;
    LOOP for (int o = 0; o < 16; o++) { int w = sub_group_broadcast(v, o); below += w < id; int q = w == id; same += q; before += q & (b + o < me); } }
  int u = 0, all = 0; for (int k = 0; k < 4; k++) { uint m = seen[k]; all += popcount(m); u += popcount(k < id >> 5 ? m : k == id >> 5 ? m & ((1u << (id & 31)) - 1) : 0u); }
  if (me < n) { P[400 + below + before] = me; if (!before) { P[8 + 3 * u] = id; P[9 + 3 * u] = below; P[10 + 3 * u] = same; } } if (!me) { P[0] = all; P[1] = P[2] = 0; }
}
#endif
inline int claim(global int *c) { int v = 0; if (!L) v = atomic_inc(c); return sub_group_broadcast(v, 0); }
#define PAIR(j) P[400 + q[1] + k + min(j, q[2] - k - 1)]      /* past the last pair: the last again, which writes the same values */
#define ACT(ga, up) convert_half(th(ga * .25f) * 4 / (1 + native_exp(-ga)) * th(up * .04f) * 25 / XS)
#define ZAT(c) (((c) & ~127) + (((c) & 1) * 4 + ((c) >> 2 & 1) * 2 + ((c) >> 1 & 1)) * 16 + ((c) >> 6 & 1) * 8 + ((c) >> 3 & 7))      /* so that `act` finds the 4 bytes of a lane in 4 vectors */
#define XU(j) RU4(XE + (pr[j] >> 3) * XEROW + c * 256)
// the piece's 4 rows (2 gate, 2 up) for N pairs, and the activation
#define UPN(N, N0, MORE) { int a[4][N], pr[N]; for (int j = 0; j < N; j++) pr[j] = PAIR(j); ZERO(4, N) TIMES(4, 0, 0, 9, XU, N0, MORE) \
  for (int j = 0; j < N; j++) { float z = RF1(XE + (pr[j] >> 3) * XEROW + H) / 16; for (int i = 0; i < 2; i++) { float ga = sub_group_reduce_add(convert_float(a[i][j]) * z) * convert_float(sc[r + i]), up = sub_group_reduce_add(convert_float(a[2 + i][j]) * z) * convert_float(sc[r + i + I]); if (!L) ZE[pr[j] * I + ZAT(r + i)] = ACT(ga, up); } } }
// Experts. Threads claim the next piece until none are left: 4,608 bytes in one stretch, which reads 9-20% faster than the same rows apart (host.c packs them so).
#define PIECE 4608
#define NEXT(counter, per, base) int c = claim(P + counter), e = c / (per), at = c % (per); if (e >= ne) return; \
  int q[3] = {P[8 + 3 * e], P[9 + 3 * e], P[10 + 3 * e]}; global const uchar *W = EW + (long)q[0] * EXPERT + base + at * PIECE;
#define EXPERT 3981312
// Batches of more than 8 tokens use a second program (BIG) with half the threads and twice the registers: all inputs of a pass are on their way at once
#ifdef BIG
#define EACH(k1, k2, k4, k8) for (int k = 0; k < q[2]; k += 8) { int n = q[2] - k; if (n == 1) k1 else if (n == 2) k2 else if (n <= 4) k4 else k8 }
SG kernel void upm(global const uchar *EW, global const half *ES, global const char *XE, global half *ZE, global int *P) {
  int ne = P[0]; for (;;) { NEXT(1, I / 2, 0) int r = at * 2; global const half *sc = ES + q[0] * 2 * H; EACH(UPN(1, 1, ), UPN(2, 2, ), UPN(4, 4, ), UPN(8, 8, )) }
}
#else
#define EACH(k1, k2, k4, k8) { int k = 0, n = q[2]; if (n == 1) k1 else if (n == 2) k2 else if (n <= 4) k4 else k8 }      /* at most 8 tokens, and a token takes an expert once */
SG kernel void up(global const uchar *EW, global const half *ES, global const char *XE, global half *ZE, global int *P) {
  int ne = P[0]; for (;;) { NEXT(1, I / 2, 0) int r = at * 2; global const half *sc = ES + q[0] * 2 * H; EACH(UPN(1, 1, ), UPN(2, 2, ), UPN(4, 3, ALSO(4, XU, 3, 4)), UPN(8, 3, ALSO(4, XU, 3, 6) ALSO(4, XU, 6, 8))) }
}
#endif
#define ZROW 1216
#ifndef BIG
// activations -> 8-bit inputs of `down`, with a scale per lane (72 columns)
SG kernel void act(global const half *ZE, global char *ZI) {
  int k = get_group_id(0) + get_group_id(1) * 8; half8 x[9]; half h_ = 2e-3h; global char *d = ZI + k * ZROW; for (int c = 0; c < 9; c++) x[c] = RH8(ZE + k * I + c * 128); for (int c = 0; c < 9; c++) { half8 y = fabs(x[c]); half4 z = fmax(y.lo, y.hi); z.lo = fmax(z.lo, z.hi); h_ = fmax(h_, fmax(z.s0, z.s1)); } float b = h_;
  b /= 127; half q = 127 / h_ * .9995f; intel_sub_group_block_write((global uint *)(d + I), as_uint(b)); for (int c = 0; c < 9; c++) { half8 y = rint(x[c] * (half8)q); intel_sub_group_block_write2((global uint *)(d + c * 128), (uint2)(as_uint(convert_char4(y.lo)), as_uint(convert_char4(y.hi)))); }
}
#endif
// rows h.. h + R - 1 of a piece's 8 for N pairs; a row's 128 columns are half a block
#define XD(j) RU2(ZI + pr[j] * ZROW + c * 128)
#define DOTD(R, A, B) for (int j = A; j < B; j++) { for (int i = 0; i < R / 2; i++) { DOT(a[2 * i][j], w[i].s0, x[j - A].s0) DOT(a[2 * i + 1][j], w[i].s1, x[j - A].s0) } for (int i = 0; i < R / 2; i++) { DOT(a[2 * i][j], u[i].s0, x[j - A].s1) DOT(a[2 * i + 1][j], u[i].s1, x[j - A].s1) } }
#define ALSOD(R, A, B) { uint2 x[B - A]; for (int j = A; j < B; j++) x[j - A] = XD(j); DOTD(R, A, B) }
#define DOWNN(N, R, h, N0, MORE) { int a[R][N], pr[N]; for (int j = 0; j < N; j++) pr[j] = PAIR(j); ZERO(R, N) \
  LOOP for (int c = 0; c < 9; c++) { uint2 u[R / 2], w[R / 2]; for (int i = 0; i < R / 2; i++) u[i] = RU2(W + c * 512 + (h / 2 + i) * 128); uint2 x[N0]; for (int j = 0; j < N0; j++) x[j] = XD(j); UNPACK(R / 2) DOTD(R, 0, N0) MORE } \
  for (int j = 0; j < N; j++) { float z = RF1(ZI + pr[j] * ZROW + I); for (int i = 0; i < R; i++) { float v = sub_group_reduce_add(convert_float(a[i][j]) * z) * convert_float(sc[r + h + i]); if (!L) YE[pr[j] * H + r + h + i] = v; } } }
#ifdef BIG
SG kernel void downm(global const uchar *EW, global const half *ES, global const char *ZI, global float *YE, global int *P) {
  int ne = P[0]; for (;;) { NEXT(2, H / 8, 2654208) int r = at * 8; global const half *sc = ES + q[0] * 2 * H + H; EACH(DOWNN(1, 8, 0, 1, ), DOWNN(2, 8, 0, 2, ), DOWNN(4, 8, 0, 4, ), DOWNN(8, 8, 0, 4, ALSOD(8, 4, 8))) }
}
#else
SG kernel void down(global const uchar *EW, global const half *ES, global const char *ZI, global float *YE, global int *P) {
  int ne = P[0]; for (;;) { NEXT(2, H / 8, 2654208) int r = at * 8; global const half *sc = ES + q[0] * 2 * H + H;
    EACH(DOWNN(1, 8, 0, 1, ), DOWNN(2, 8, 0, 2, ), { DOWNN(4, 4, 0, 4, ) DOWNN(4, 4, 4, 4, ) }, { DOWNN(8, 4, 0, 4, ALSOD(4, 4, 8)) DOWNN(8, 4, 4, 4, ALSOD(4, 4, 8)) }) }
}
// The same for a single token, which is most of the time when guessing does not pay: small code without the other cases
#define UP1 { int r = c % (I / 2) * 2, k = 0, q[3] = {id, P[9 + 3 * e], 1}; global const half *sc = ES + id * 2 * H; UPN(1, 1, ) }
#define DOWN1 { int r = c % (H / 8) * 8, k = 0, q[3] = {id, P[9 + 3 * e], 1}; global const half *sc = ES + id * 2 * H + H; DOWNN(1, 8, 0, 1, ) }
#define END1(n) if (c >= n) return;
#define PIECE1(per, base) int e = c / (per), id = P[8 + 3 * e]; global const uchar *W = EW + (long)id * EXPERT + base + c % (per) * PIECE;
SG kernel void up1(global const uchar *EW, global const half *ES, global const char *XE, global half *ZE, global int *P) {
  LOOP for (;;) { int c = claim(P + 1); END1(4 * I) PIECE1(I / 2, 0) UP1 }
}
SG kernel void down1(global const uchar *EW, global const half *ES, global const char *ZI, global float *YE, global int *P) {
  LOOP for (;;) { int c = claim(P + 2); END1(H) PIECE1(H / 8, 2654208) DOWN1 }
}
// weighted sum of each token's experts, short convolution, new state
#define MIXED(u, y) float8 y = 0; for (int k = 0; k < 8; k++) y += WT[(u) * 8 + k] * RF8(YE + ((u) * 8 + k) * H + s * 128);
SG kernel void merge(global const float *YE, global const float *WT, global const float *FB, global half *MR, global const float *PART, global float *HS, global float *HN, global const int *U, int out, local float *S) {
  int t = get_group_id(1), s = get_sub_group_id(), pos = U[1]; global const float *tap = FB + MLP_CONV + s * 128; global half *R = MR + s * 128; MIXED(t, x) float8 y = x + x * RF8(tap);
  for (int j = 1; j < 4; j++) { if (t >= j) { MIXED(t - j, z) y += RF8(tap + j * H) * F8(convert_half8(z)); } else if (pos + t >= j) y += RF8(tap + j * H) * F8(RH8(R + ((pos + t - j) & (RR - 1)) * H)); }
  WH8(R + ((pos + t) & (RR - 1)) * H, convert_half8(x)); y = y * 0.4472135955f + RF8(PART + t * H + s * 128); float a[1] = {sum8(y * y)}; wsum(S, a, 1); WF8(HS + ST(out), y); WF8(HN + ST(out), y * inv(a[0]));
}
// what the draft model and the output layer read: three states on the way and the normalised final mix [t][4][H]
SG kernel void finish(global const float *HS, global const float *HN, global const float *FB, global float *FE, global half *XH, int4 blk, int4 cfg, int4 tap, local float *S) {
  int t = get_group_id(1), s = get_sub_group_id(), n = cfg.x + 1, id[5] = {blk.x, blk.y, blk.z, blk.w, 0}; id[cfg.x] = cfg.y; float a[8]; float8 q = RF8(FB + s * 128), x = 0; for (int k = 0; k < n; k++) a[k] = sum8(RF8(HN + ST(id[k])) * q); wsum(S, a, n); softmax(a, n);
  for (int k = 0; k < n; k++) x += a[k] * RF8(HN + ST(id[k])); a[0] = sum8(x * x); wsum(S, a, 1); global float *f = FE + t * 4 * H + s * 128; WF8(f, RF8(HS + ST(tap.x))); WF8(f + H, RF8(HS + ST(tap.y))); WF8(f + 2 * H, RF8(HS + ST(tap.z))); x *= inv(a[0]) * RF8(FB + H + s * 128); WF8(f + 3 * H, x); WH8(XH + t * H + s * 128, convert_half8(x / XS));
}
// ---- the draft model: 8 slots (the last token, then 7 masks) through 3 layers, looking at the main model's last DP tokens and at each other.
// Its keys and values of those tokens (d_mix, d_rows, d_keys) are made at the end of every run of the main model
#define DP 1023
SG kernel void d_norm(global float *R, global const float *A, global const float *N, global half *X, int more, local float *S) {
  int t = get_group_id(1), s = get_sub_group_id(), o = t * H + s * 128; float8 x = RF8(A + o); if (more) x += RF8(R + o); WF8(R + o, x);
  float a[1] = {sum8(x * x)}; wsum(S, a, 1); WH8(X + o, convert_half8(x * rsqrt(a[0] / H + 1e-12f) / XS * RF8(N + s * 128)));
}
// Y [t][step] = X [t][cols] W', INT4 rows with one scale each, in pairs: 128 bytes of one (its columns 0-127 low, 128-255 high), 128 of the other
SG kernel void d_rows(global const uchar *W0, global const float *sc, global const half *X, global float *Y, int cols, int step) {
  int row = get_group_id(0) * 4, t = get_group_id(1) * 8; X += t * cols;
  LOOP for (int p = row; p < row + 4; p += 2) { global const uchar *W = W0 + (long)p * (cols / 2); float a[2][8]; for (int j = 0; j < 8; j++) a[0][j] = a[1][j] = 0;
    LOOP for (int c = 0; c < cols; c += 256) { uchar8 u = intel_sub_group_block_read_uc8(W + c), v = intel_sub_group_block_read_uc8(W + c + 128);
      LOOP for (int h = 0; h < 2; h++) { uchar8 k = h ? 0 : 4; half8 w = convert_half8(as_char8((u << k) & (uchar8)0xF0)), z = convert_half8(as_char8((v << k) & (uchar8)0xF0));
        for (int j = 0; j < 8; j++) { half8 x = RH8(X + j * cols + c + h * 128); a[0][j] += convert_float(dot8(w, x)); a[1][j] += convert_float(dot8(z, x)); } } }
    for (int r = 0; r < 2; r++) for (int j = 0; j < 8; j++) { float o = sub_group_reduce_add(a[r][j]); if (!L) Y[(t + j) * step + p + r] = o * sc[p + r]; } }
}
inline float8 d_turn(float8 x, global const float *N, global const float *CS) {            // unit size, learned scale, then rotated by the position
  x *= rsqrt(sub_group_reduce_add(sum8(x * x)) / 128 + 1e-12f) * RF8(N); float4 c = as_float4(intel_sub_group_block_read4((global const uint *)CS)), s = as_float4(intel_sub_group_block_read4((global const uint *)CS + 64)); return (float8)(x.lo * c - x.hi * s, x.hi * c + x.lo * s);
}
// queries -> Q [head / 3][slot * 3 + head % 3][128], the block's own keys and values -> Q [8 and 9][head * 8 + slot]
SG kernel void d_qkv(global const float *Y, global const float *N, global const float *CS, global half *Q) {
  int h = get_group_id(0), t = get_group_id(1); float8 x = RF8(Y + t * 5120 + h * 128); if (h < 32) x = d_turn(x, N + (h < 24 ? 0 : 128), CS + t * 128);
  WH8(Q + (h < 24 ? h / 3 * 24 + t * 3 + h % 3 : 192 + (h - 24) * 8 + t) * 128, convert_half8(x));
}
SG kernel void d_attn(global const half *Q, global const half *KV, global half *O, global const int *U, local float *S) {
  int g = get_group_id(0), f = get_group_id(1) * 4, s = get_sub_group_id(), n = U[0], junk = U[1], have = min(n, DP), at = n % DP; half8 q[4], o[4]; float m[4], z[4];
  for (int j = 0; j < 4; j++) { q[j] = RH8(Q + (g * 24 + f + j) * 128); o[j] = 0; m[j] = -1e30f; z[j] = 0; }
  LOOP for (int i = s; i < DP + 8; i += 8) { global const half *k, *v; if (i < DP) { int d = i - at; d += d < 0 ? DP : 0; if (i >= have || d < junk) continue; k = KV + (g * DP + i) * 128; v = k + 8 * DP * 128; } else { k = Q + (192 + g * 8 + i - DP) * 128; v = k + 64 * 128; }
    half8 y = RH8(k), w = RH8(v); for (int j = 0; j < 4; j++) { float a = sub_group_reduce_add(convert_float(dot8(q[j], y))) * 0.08838834764f, b = fmax(m[j], a), r = native_exp(m[j] - b), e = native_exp(a - b); m[j] = b; z[j] = z[j] * r + e; o[j] = fma(o[j], (half8)convert_half(r), w * (half8)convert_half(e)); } }
  local float *d = S + s * 264; for (int j = 0; j < 4; j++) { local half *p = (local half *)d + j * 128 + L; p[0] = o[j].s0; p[16] = o[j].s1; p[32] = o[j].s2; p[48] = o[j].s3; p[64] = o[j].s4; p[80] = o[j].s5; p[96] = o[j].s6; p[112] = o[j].s7; if (!L) { d[256 + j] = m[j]; d[260 + j] = z[j]; } }
  barrier(CLK_LOCAL_MEM_FENCE); int j = s >> 1, c = (s & 1) * 64 + L; float b = -1e30f, y = 0; float4 r = 0; for (int i = 0; i < 8; i++) b = fmax(b, S[i * 264 + 256 + j]);
  for (int i = 0; i < 8; i++) { float e = native_exp(S[i * 264 + 256 + j] - b); local const half *p = (local const half *)(S + i * 264) + j * 128 + c; y += e * S[i * 264 + 260 + j]; r += e * (float4)(p[0], p[16], p[32], p[48]); }
  r /= y; global half *w = O + (f + j) / 3 * 3072 + (g * 3 + (f + j) % 3) * 128 + c; half4 u = convert_half4(r / XS); w[0] = u.s0; w[16] = u.s1; w[32] = u.s2; w[48] = u.s3;
}
SG kernel void d_act(global const float *Y, global half *X) {
  int o = get_group_id(0) * 128, t = get_group_id(1); float8 g = RF8(Y + t * 18432 + o), u = RF8(Y + t * 18432 + 9216 + o); WH8(X + t * 9216 + o, convert_half8(g / (1 + native_exp(-g)) * u / XS));
}
SG kernel void d_mix(global const float *F, global const float *M, global const float *N, global half *X, local float *S) {
  int r = get_group_id(1) % 3, t = get_group_id(1) / 3, s = get_sub_group_id(), o = s * 128; float8 x = 0; for (int i = 0; i < 4; i++) x += M[r * 4 + i] * RF8(F + (t * 4 + i) * H + o);
  float a[1] = {sum8(x * x)}; wsum(S, a, 1); WH8(X + (r * MT + t) * H + o, convert_half8(x * inv(a[0]) / XS * RF8(N + r * H + o)));
}
SG kernel void d_keys(global const float *Y, global const float *N, global const float *CS, global half *KV, global const int *U) {
  int h = get_group_id(0) & 15, l = get_group_id(0) >> 4, t = get_group_id(1); float8 x = RF8(Y + (l * MT + t) * 2048 + h * 128); if (h < 8) x = d_turn(x, N + l * 128, CS + t * 128); WH8(KV + ((l * 16 + h) * DP + (U[1] + t) % DP) * 128, convert_half8(x));
}
// for convert_int4.py: copies a kernel's inputs out
SG kernel void grab(global const half *A, global half *B, int n) { int o = get_global_id(1) * n + get_group_id(0) * 128; WH8(B + o, RH8(A + o)); }
#endif
