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
// Loop gates: x <- (1 - tanh f) x + tanh(g) m, where f and g are low-rank (64) functions of both, normalised. Three kernels, because the small matrices
// are quick to multiply but slow to wait for: `pre`/`route` leave x and m in GX [gate][t][2][H], gate_down spreads the 64 rows over threads, gate_up applies
SG kernel void gate_down(global const half *HB, global const float *GX, global const float *GS, global float *GZ, int i0, int ni) {
  int r = get_group_id(0), i = i0 + get_group_id(1) % ni, t = get_group_id(1) / ni; global const half *d = HB + DOWN + (i * 64 + r) * 2 * H; global const float *x = GX + (i * MT + t) * 2 * H; float a = 0, b = 0;
  LOOP for (int c = 0; c < H; c += 256) { half8 u = RH8(d + c), v = RH8(d + c + 128), p = RH8(d + H + c), q = RH8(d + H + c + 128); a += sum8(F8(u) * RF8(x + c)) + sum8(F8(v) * RF8(x + c + 128)); b += sum8(F8(p) * RF8(x + H + c)) + sum8(F8(q) * RF8(x + H + c + 128)); }
  a = sub_group_reduce_add(a * GS[(i * MT + t) * 2] + b * GS[(i * MT + t) * 2 + 1]); if (!L) GZ[(i * MT + t) * 64 + r] = a;
}
inline void experts_input(global half *X, global half *XE, int t, int s, float8 x) {     // plain for the router, for the experts in the order of the weights' words: vector j * 4 + k, lane l of a block of 256 is column k * 64 + l * 4 + j
  int l = L; half8 e = convert_half8(x / XS); WH8(X + t * H + s * 128, e); global half *d = XE + t * H + (s & ~1) * 128 + (s & 1) * 32 + l / 4 + (l & 3) * 64;
  d[0] = e.s0; d[4] = e.s1; d[8] = e.s2; d[12] = e.s3; d[16] = e.s4; d[20] = e.s5; d[24] = e.s6; d[28] = e.s7;
}
// spread over all cores, 16 columns per thread: a single work group sits on one core and reads at only 14 GB/s
SG kernel void gate_up(global const half *HB, global float *GX, global const float *GZ, int i0, int ni) {
  int b = get_group_id(0), i = i0 + get_group_id(1) % ni, t = get_group_id(1) / ni; global const half *w = HB + FG + i * 128 * H + b * 1024; float4 z = as_float4(intel_sub_group_block_read4((global const uint *)(GZ + (i * MT + t) * 64))); float f = 0, g = 0;
#define ZR(q, e) (float8)(sub_group_broadcast(z.s##q, e), sub_group_broadcast(z.s##q, e + 1), sub_group_broadcast(z.s##q, e + 2), sub_group_broadcast(z.s##q, e + 3), sub_group_broadcast(z.s##q, e + 4), sub_group_broadcast(z.s##q, e + 5), sub_group_broadcast(z.s##q, e + 6), sub_group_broadcast(z.s##q, e + 7))
#define UP(q, e) { float8 y = ZR(q, e); f += sum8(F8(RH8(w + (q * 16 + e) * 16)) * y); g += sum8(F8(RH8(w + 64 * H + (q * 16 + e) * 16)) * y); }
  UP(0, 0) UP(0, 8) UP(1, 0) UP(1, 8) UP(2, 0) UP(2, 8) UP(3, 0) UP(3, 8)
  global float *x = GX + (i * MT + t) * 2 * H + b * 16; intel_sub_group_block_write((global uint *)x, as_uint((1 - th(f)) * RF1(x) + th(g) * RF1(x + H)));
}
SG kernel void gate_norm(global const float *FB, global const float *GX, global half *X, global half *XE, int i0, int ni, int full, local float *S) {
  int i = i0 + get_group_id(1) % ni, t = get_group_id(1) / ni, s = get_sub_group_id(); float8 x = RF8(GX + (i * MT + t) * 2 * H + s * 128); float a[1] = {sum8(x * x)}; wsum(S, a, 1); x *= inv(a[0]) * RF8(FB + (i == 3 ? MLP_NORM : IN_NORM + (full ? i : 0) * H) + s * 128);
  if (i == 3) experts_input(X, XE, t, s, x); else WH8(X + (i * MT + t) * H + s * 128, convert_half8(x / XS));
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
  else { if (g < 4) z = ahead(HB + RP + g * 4096, 8); else { int j = g - 4, h = j & 7, b = j >> 4; global const half *p = (j & 8 ? VC : KC) + (h * cap + b * 32) * 128; if (b * 32 < min(q, 256)) z = ahead(p, 8); } }
  if (z == 0x12345678 && q < 0) no[0] = 1;
}
SG kernel void start(global const float *IN, global float *HS, global float *HN, local float *S) {
  int t = get_group_id(1), s = get_sub_group_id(); float8 x = RF8(IN + t * H + s * 128); float a[1] = {sum8(x * x)}; wsum(S, a, 1); WF8(HS + t * H + s * 128, x); WF8(HN + t * H + s * 128, x * inv(a[0]));
}
// residual attention, loop gates and norms -> matrix inputs X [query|key|value][t][H].  cfg = blocks before this visit, source state, message states 0 and 1
SG kernel void pre(global const float *HN, global const float *FB, global half *X, global float *GX, global float *GS, int4 blk, int4 cfg, int full, int loop, local float *S) {
  int ni = full || loop ? 3 : 1, i = get_group_id(1) % ni, t = get_group_id(1) / ni, s = get_sub_group_id(), n = cfg.x + 1, id[5] = {blk.x, blk.y, blk.z, blk.w, 0}; id[cfg.x] = cfg.y; float a[8], b[2];
  float8 q = RF8(FB + ATTN_Q + (full ? i : 0) * H + s * 128); for (int k = 0; k < n; k++) a[k] = sum8(RF8(HN + ST(id[k])) * q);
  if (loop) { q = RF8(FB + MSG_Q + i * H + s * 128); a[n] = sum8(RF8(HN + ST(cfg.z)) * q); a[n + 1] = sum8(RF8(HN + ST(cfg.w)) * q); }
  wsum(S, a, n + 2 * loop); if (loop) { b[0] = a[n]; b[1] = a[n + 1]; softmax(b, 2); } softmax(a, n);
  float8 x = 0; for (int k = 0; k < n; k++) x += a[k] * RF8(HN + ST(id[k]));
  if (loop) { to_gate(GX, GS, i, t, s, x, b[0] * RF8(HN + ST(cfg.z)) + b[1] * RF8(HN + ST(cfg.w)), S); return; }
  a[0] = sum8(x * x); wsum(S, a, 1); WH8(X + (i * MT + t) * H + s * 128, convert_half8(x * inv(a[0]) / XS * RF8(FB + IN_NORM + (full ? i : 0) * H + s * 128)));
}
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
// query, gate, distance, key and value rows
#define IN4 const int cols = H, step = ROWS; int row = g * 4; global const uchar *W = W0 + (long)g * 4992; global const half *sc = (global const half *)(W + 4 * I), *x0 = X + (multi && row >= R_K ? (row >= R_V ? 2 : 1) * MT * H : 0);
SG kernel void rows4(global const uchar *W0, global const half *X, global float *Y, global const int *U, int multi) { MANY IN4 CASES() }
#define ROWS4N(N, CV) SG kernel void rows4_##N(global const uchar *W0, global const half *X, global float *Y, global const int *U, int multi) { int g = get_group_id(0), t = 0; IN4 ROWS4(N, CV) }
BATCHES(ROWS4N, )
// output rows: 3072 columns
#define OUT4 const int cols = 3072, step = H; int row = g * 4; global const uchar *W = W0 + 10702848 + (long)g * 6656; global const half *sc = (global const half *)(W + 6144), *x0 = X;
SG kernel void out4(global const uchar *W0, global const half *X, global float *Y, global const int *U) { MANY OUT4 CASES() }
#define OUT4N(N, CV) SG kernel void out4_##N(global const uchar *W0, global const half *X, global float *Y, global const int *U) { int g = get_group_id(0), t = 0; OUT4 ROWS4(N, CV) }
BATCHES(OUT4N, )
// output layer
#define LOG4 const int cols = H, step = NVR; int row = g * 4; global const uchar *W = W0 + (long)g * 4992; global const half *sc = (global const half *)(W + 4 * I), *x0 = X + U[3] * H;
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
// per token 64 pieces: 24 queries, 8 keys, 8 values, 24 rows of the distance bias
SG kernel void qkv(global const float *Y, global const float *SK, global const float *FB, global const half *HB, global half *Q, global half *KR, global half *VR, global half *KC, global half *VC, global float *B, global const int *U, int full, int cap) {
  int j = get_group_id(0), t = get_group_id(1), pos = U[1], p = pos + t, l = L; global const float *y = Y + t * ROWS;
  float tau = full && p >= FLOOR ? 1 + .1f * log((p + 1) / (float)FLOOR) : 1.f;      // global layers sharpen their attention in long contexts
  if (j < 24) { float8 q = RF8(y + j * 128); float n = sub_group_reduce_add(sum8(q * q)); WH8(Q + (t * 24 + j) * 128, convert_half8(q * fmin(1.f, 22.627417f * rsqrt(n + 1e-9f)) * tau)); }
  else if (j < 40) { int v = j >= 32, h = (j - 24) & 7, o = (v ? R_V : R_K) + h * 128; global const float *Y0 = Y + o, *tap = FB + (v ? V_CONV : K_CONV) + h * 128; global half *R = (v ? VR : KR) + h * 128; float8 x = RF8(y + o), z = x;
    LOOP for (int k = 0; k < 4; k++) { float8 a = RF8(tap + k * 1024); if (full) a += SK[t * 88 + (v ? 56 : 24) + h * 4 + k]; z += a * PAST(Y0, ROWS, R, 1024, k); }
    WH8(R + (p & (RR - 1)) * 1024, convert_half8(x)); z *= full ? 1 / 3.f : 0.4472135955f; float n = sub_group_reduce_add(sum8(z * z)); int c = p % cap;
    if (v) WH8(VC + (h * cap + c) * 128, convert_half8(z * rsqrt(n / 128 + 1e-12f)));
    else { half8 k = convert_half8(z * fmin(1.f, 22.627417f * rsqrt(n + 1e-9f))); global half *d = KC + (h * cap + (c & ~15)) * 128 + l * 16 + (c & 15); d[0] = k.s0; d[256] = k.s1; d[512] = k.s2; d[768] = k.s3; d[1024] = k.s4; d[1280] = k.s5; d[1536] = k.s6; d[1792] = k.s7; } }
  else { int h = j - 40; float r = RF1(y + R_R + h * 16); r *= fmin(1.f, 8 * rsqrt(sub_group_reduce_add(r * r) + 1e-9f)) * tau; float rb[16];
#define RB(k) rb[k] = sub_group_broadcast(r, k);
    RB(0) RB(1) RB(2) RB(3) RB(4) RB(5) RB(6) RB(7) RB(8) RB(9) RB(10) RB(11) RB(12) RB(13) RB(14) RB(15)
    for (int c = max(0, 1023 - p) & ~127; c < 1024; c += 128) { float8 a = 0; for (int k = 0; k < 16; k++) a += rb[k] * F8(RH8(HB + RP + k * 1024 + c)); WF8(B + (t * 24 + h) * 1056 + 16 + c, a); } }
}
// one token, one key head, its three query heads. Keys are stored [block of 16 positions][128][16], values [position][128]
// The caches are cut into 16 strands of blocks. 16 threads take one each, 8 threads two after another; both add strand k to k + 8 first and then k = 0..7, so that
// the sums come out the same to the bit whatever the batch size
#define KD(c, e) { half8 k = RH8(K0 + ph + (c * 16 + e) * 16); for (int j = 0; j < 3; j++) { half z = qh[j].s##c; a[j] += convert_float(hsum8(k * (half8)(sub_group_broadcast(z, e), sub_group_broadcast(z, e + 1), sub_group_broadcast(z, e + 2), sub_group_broadcast(z, e + 3), sub_group_broadcast(z, e + 4), sub_group_broadcast(z, e + 5), sub_group_broadcast(z, e + 6), sub_group_broadcast(z, e + 7)))); } }
#define KDD(c) KD(c, 0) KD(c, 8)
#define VD(i) { float8 v = F8(RH8(V0 + ph + i * 128)); for (int j = 0; j < 3; j++) o[j] += sub_group_broadcast(a[j], i) * v; }
#define ATTN(name, NS) SG kernel void name(global const half *Q, global const half *KC, global const half *VC, global const float *B, global const float *SK, global const float *Y, global half *O, global const int *U, int full, int cap, local float *S) { \
  int g = get_group_id(1) & 7, t = get_group_id(1) >> 3, s = get_sub_group_id(), l = L, q = U[1] + t, lo = full ? 0 : max(0, q - 1023); half8 qh[3]; for (int j = 0; j < 3; j++) qh[j] = RH8(Q + (t * 24 + g * 3 + j) * 128); \
  float8 o[3] = {0, 0, 0}; float tot[3] = {0, 0, 0}, first[3]; global const half *K0 = KC + g * cap * 128, *V0 = VC + g * cap * 128; \
  for (int half2 = 0; half2 < 16 / NS; half2++) { if (half2) { for (int j = 0; j < 3; j++) { local float *d = S + s * 400 + j * 128 + l; d[0] = o[j].s0; d[16] = o[j].s1; d[32] = o[j].s2; d[48] = o[j].s3; d[64] = o[j].s4; d[80] = o[j].s5; d[96] = o[j].s6; d[112] = o[j].s7; first[j] = tot[j]; o[j] = 0; tot[j] = 0; } } \
  LOOP for (int b = lo / 16 + s + half2 * 8; b <= q / 16; b += 16) { int ph = b % (cap / 16) * 2048; float a[3] = {0, 0, 0}; \
    KDD(0) KDD(1) KDD(2) KDD(3) KDD(4) KDD(5) KDD(6) KDD(7) \
    int p = b * 16 + l, at = 1039 - q + b * 16; for (int j = 0; j < 3; j++) { float e = a[j] * 0.08838834764f + (at >= 0 ? RF1(B + (t * 24 + g * 3 + j) * 1056 + at) : 0.f); a[j] = p < lo || p > q ? 0.f : exp(e - 40); tot[j] += a[j]; } \
    VD(0) VD(1) VD(2) VD(3) VD(4) VD(5) VD(6) VD(7) VD(8) VD(9) VD(10) VD(11) VD(12) VD(13) VD(14) VD(15) } } \
  if (NS == 8) for (int j = 0; j < 3; j++) { local float *d = S + s * 400 + j * 128 + l; o[j] = (float8)(d[0], d[16], d[32], d[48], d[64], d[80], d[96], d[112]) + o[j]; } \
  for (int j = 0; j < 3; j++) { local float *d = S + s * 400 + j * 128 + l; d[0] = o[j].s0; d[16] = o[j].s1; d[32] = o[j].s2; d[48] = o[j].s3; d[64] = o[j].s4; d[80] = o[j].s5; d[96] = o[j].s6; d[112] = o[j].s7; float z = sub_group_reduce_add(tot[j]); if (NS == 8) z = sub_group_reduce_add(first[j]) + z; if (!l) S[s * 400 + 384 + j] = z; } \
  barrier(CLK_LOCAL_MEM_FENCE); \
  for (int j = 0; j < 3; j++) { float z = exp(SK[t * 88 + g * 3 + j] - 40); for (int k = 0; k < 8; k++) z += NS == 8 ? S[k * 400 + 384 + j] : S[k * 400 + 384 + j] + S[k * 400 + 3584 + j]; tot[j] = 1 / z; } \
  for (int c = s; c < 24; c += NS) { float v = 0; for (int k = 0; k < 8; k++) v += NS == 8 ? S[k * 400 + c * 16 + l] : S[k * 400 + c * 16 + l] + S[k * 400 + 3200 + c * 16 + l]; int d = (g * 3 + c / 8) * 128 + (c & 7) * 16 + l; v *= tot[c / 8] / (1 + exp(-Y[t * ROWS + R_G + d])); O[t * 3072 + d] = convert_half(v); } \
}
ATTN(attn, 16)
ATTN(attn8, 8)
// attention output -> residual part, then the expert input
SG kernel void route(global const float *HS, global const float *HN, global const float *FB, global const float *AY, global half *AR, global float *PART, global half *X, global half *XE, global float *GX, global float *GS, global const int *U, int4 blk, int4 cfg, int bound, int loop, local float *S) {
  int t = get_group_id(1), s = get_sub_group_id(), l = L, pos = U[1], n = cfg.x, id[5] = {blk.x, blk.y, blk.z, blk.w, 0}; float a[8], b[2]; if (bound) id[n++] = cfg.y;
  float8 x = RF8(AY + t * H + s * 128), part = x; global const float *Y0 = AY + s * 128; global half *R = AR + s * 128; for (int k = 0; k < 4; k++) part += RF8(FB + ATTN_CONV + k * H + s * 128) * PAST(Y0, H, R, H, k);
  WH8(R + ((pos + t) & (RR - 1)) * H, convert_half8(x)); part *= 0.4472135955f; if (!bound) part += RF8(HS + ST(cfg.y)); WF8(PART + t * H + s * 128, part);
  float8 q = RF8(FB + MLP_Q + s * 128); for (int k = 0; k < n; k++) a[k] = sum8(RF8(HN + ST(id[k])) * q); a[n] = sum8(part * q); a[n + 1] = sum8(part * part);
  if (loop) { q = RF8(FB + MSG_Q + 3 * H + s * 128); a[n + 2] = sum8(RF8(HN + ST(cfg.z)) * q); a[n + 3] = sum8(RF8(HN + ST(cfg.w)) * q); }
  wsum(S, a, n + 2 + 2 * loop); if (loop) { b[0] = a[n + 2]; b[1] = a[n + 3]; softmax(b, 2); } float pn = inv(a[n + 1]); a[n] *= pn; softmax(a, n + 1);
  x = a[n] * pn * part; for (int k = 0; k < n; k++) x += a[k] * RF8(HN + ST(id[k]));
  if (loop) { to_gate(GX, GS, 3, t, s, x, b[0] * RF8(HN + ST(cfg.z)) + b[1] * RF8(HN + ST(cfg.w)), S); return; }
  a[0] = sum8(x * x); wsum(S, a, 1); experts_input(X, XE, t, s, x * inv(a[0]) * RF8(FB + MLP_NORM + s * 128));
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
SG kernel void plan(global const int *ID, global int *P, global const int *U, local volatile uint *seen) {
  int n = U[0] * 8, s = get_sub_group_id(), me = s * 16 + L; if (!s && L < 4) seen[L] = 0; barrier(CLK_LOCAL_MEM_FENCE);
  int id = me < n ? ID[me] : 999, below = 0, same = 0, before = 0; if (me < n) atomic_or(seen + (id >> 5), 1u << (id & 31)); barrier(CLK_LOCAL_MEM_FENCE);
  LOOP for (int b = 0; b < n; b += 16) { int v = as_int(intel_sub_group_block_read((global const uint *)(ID + b))); if (b + 16 > n) v = b + L < n ? v : 1000;
    LOOP for (int o = 0; o < 16; o++) { int w = sub_group_broadcast(v, o); below += w < id; int q = w == id; same += q; before += q & (b + o < me); } }
  int u = 0, all = 0; for (int k = 0; k < 4; k++) { uint m = seen[k]; all += popcount(m); u += popcount(k < id >> 5 ? m : k == id >> 5 ? m & ((1u << (id & 31)) - 1) : 0u); }
  if (me < n) { P[400 + below + before] = me; if (!before) { P[8 + 3 * u] = id; P[9 + 3 * u] = below; P[10 + 3 * u] = same; } } if (!me) { P[0] = all; P[1] = P[2] = 0; }
}
inline int claim(global int *c) { int v = 0; if (!L) v = atomic_inc(c); return sub_group_broadcast(v, 0); }
#define PAIR(j) P[400 + q[1] + k + min(j, q[2] - k - 1)]      /* past the last pair: the last again, which writes the same values */
#define UPN(N) { half a[4][N]; int pr[N]; for (int j = 0; j < N; j++) { pr[j] = PAIR(j); for (int i = 0; i < 4; i++) a[i][j] = 0; } \
  LOOP for (int c = 0; c < 9; c++) { ushort4 w[4]; half8 lo[4], hi[4]; for (int i = 0; i < 4; i++) w[i] = RW4(W + c * 512 + i * 128); for (int i = 0; i < 4; i++) { lo[i] = LOW(w[i]); hi[i] = HIGH(w[i]); } \
    for (int j = 0; j < N; j++) { global const half *z = XE + (pr[j] >> 3) * H + c * 256; half8 x = RH8(z), y = RH8(z + 128); for (int i = 0; i < 4; i++) a[i][j] = chain(lo[i], x, a[i][j]); for (int i = 0; i < 4; i++) a[i][j] = chain(hi[i], y, a[i][j]); } } \
  for (int j = 0; j < N; j++) for (int i = 0; i < 2; i++) { float ga = TOTAL(a[i][j]) * 16 * convert_float(sc[r + i]), up = TOTAL(a[2 + i][j]) * 16 * convert_float(sc[r + i + I]); int c = r + i; \
    if (!L) ZE[pr[j] * I + (c & ~127) + (c & 3) * 32 + ((c >> 6) & 1) * 16 + ((c & 63) >> 2)] = convert_half(th(ga * .25f) * 4 / (1 + native_exp(-ga)) * th(up * .04f) * 25 / XS); } }
// Experts. Threads claim the next piece until none are left: 4,608 bytes in one stretch, which reads 9-20% faster than the same rows apart (host.c packs them so).
#define PIECE 4608
#define NEXT(counter, per, base) int c = claim(P + counter), e = c / (per), at = c % (per); if (e >= ne) return; \
  int q[3] = {P[8 + 3 * e], P[9 + 3 * e], P[10 + 3 * e]}; global const uchar *W = EW + (long)q[0] * EXPERT + base + at * PIECE;
#define EXPERT 3981312
// first matrices (gate and up, 2 rows each per piece) and activation
SG kernel void up(global const uchar *EW, global const half *ES, global const half *XE, global half *ZE, global int *P) {
  int ne = P[0]; for (;;) { NEXT(1, I / 2, 0) int r = at * 2; global const half *sc = ES + q[0] * 2 * H;
    for (int k = 0; k < q[2]; k += 8) { int n = min(8, q[2] - k); if (n == 1) UPN(1) else if (n == 2) UPN(2) else if (n <= 4) UPN(4) else UPN(8) } }
}
#define DROW(i) half8 w0 = LOW(v[i]), w1 = HIGH(v[i]), s = (half8)(w0.s01, w0.s45, w1.s01, w1.s45), t = (half8)(w0.s23, w0.s67, w1.s23, w1.s67);      /* a row's 128 columns are two of the four words */
#define DOWN8(N) { half a[8][N]; int pr[N]; for (int j = 0; j < N; j++) { pr[j] = PAIR(j); for (int i = 0; i < 8; i++) a[i][j] = 0; } \
  LOOP for (int c = 0; c < 9; c++) { ushort4 v[4]; half8 w[8]; for (int i = 0; i < 4; i++) v[i] = RW4(W + c * 512 + i * 128); for (int i = 0; i < 4; i++) { DROW(i) w[2 * i] = s; w[2 * i + 1] = t; } \
    for (int j = 0; j < N; j++) { half8 y = RH8(ZE + pr[j] * I + c * 128); for (int i = 0; i < 8; i++) a[i][j] = chain(w[i], y, a[i][j]); } } \
  for (int j = 0; j < N; j++) for (int i = 0; i < 8; i++) { float v = TOTAL(a[i][j]) * 16 * convert_float(sc[r + i]); if (!L) YE[pr[j] * H + r + i] = v; } }
// 8 pairs: the 8 rows in two halves, to have registers for the sums
#define DOWN4(N) LOOP for (int h = 0; h < 4; h += 2) { half a[4][N]; int pr[N]; for (int j = 0; j < N; j++) { pr[j] = PAIR(j); for (int i = 0; i < 4; i++) a[i][j] = 0; } \
  LOOP for (int c = 0; c < 9; c++) { ushort4 v[4]; half8 w[4]; for (int i = 0; i < 2; i++) v[i] = RW4(W + c * 512 + (h + i) * 128); for (int i = 0; i < 2; i++) { DROW(i) w[2 * i] = s; w[2 * i + 1] = t; } \
    for (int j = 0; j < N; j++) { half8 y = RH8(ZE + pr[j] * I + c * 128); for (int i = 0; i < 4; i++) a[i][j] = chain(w[i], y, a[i][j]); } } \
  for (int j = 0; j < N; j++) for (int i = 0; i < 4; i++) { float v = TOTAL(a[i][j]) * 16 * convert_float(sc[r + 2 * h + i]); if (!L) YE[pr[j] * H + r + 2 * h + i] = v; } }
SG kernel void down(global const uchar *EW, global const half *ES, global const half *ZE, global float *YE, global int *P) {
  int ne = P[0]; for (;;) { NEXT(2, H / 8, 2654208) int r = at * 8; global const half *sc = ES + q[0] * 2 * H + H;
    for (int k = 0; k < q[2]; k += 8) { int n = min(8, q[2] - k); if (n == 1) DOWN8(1) else if (n == 2) DOWN8(2) else if (n <= 4) DOWN8(4) else DOWN4(8) } }
}
// The same for a single token, which is most of the time when guessing does not pay: small code without the other cases
#define UP1 { int r = c % (I / 2) * 2, k = 0, q[3] = {id, P[9 + 3 * e], 1}; global const half *sc = ES + id * 2 * H; UPN(1) }
#define DOWN1 { int r = c % (H / 8) * 8, k = 0, q[3] = {id, P[9 + 3 * e], 1}; global const half *sc = ES + id * 2 * H + H; DOWN8(1) }
#define END1(n) if (c >= n) return;
#define PIECE1(per, base) int e = c / (per), id = P[8 + 3 * e]; global const uchar *W = EW + (long)id * EXPERT + base + c % (per) * PIECE;
SG kernel void up1(global const uchar *EW, global const half *ES, global const half *XE, global half *ZE, global int *P) {
  LOOP for (;;) { int c = claim(P + 1); END1(4 * I) PIECE1(I / 2, 0) UP1 }
}
SG kernel void down1(global const uchar *EW, global const half *ES, global const half *ZE, global float *YE, global int *P) {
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
