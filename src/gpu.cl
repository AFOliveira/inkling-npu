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
#define RING (1024 + H)                           /* 32-bit words per position in a visit's rings of convolution inputs */
#define THREADS 1024                              /* of the kernels `experts`: each one's first `down` piece is the number it got when `up` ran out, so the counter begins behind them */
#define DONE 2976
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
// The same for up to 16 numbers at once, one per lane and added in the same order. Small code matters: what runs in a layer visit should fit in the 96 KB instruction cache
inline float total(local float *S, float v) {
  intel_sub_group_block_write((local uint *)(S + get_sub_group_id() * 16), as_uint(v)); barrier(CLK_LOCAL_MEM_FENCE); float8 a = as_float8(intel_sub_group_block_read8((local const uint *)S)); float2 e = as_float2(intel_sub_group_block_read2((local const uint *)(S + 256)));
  a.s0 += e.x; a.s1 += e.y; a += as_float8(intel_sub_group_block_read8((local const uint *)(S + 128))); barrier(CLK_LOCAL_MEM_FENCE); float4 b = a.lo + a.hi; e = b.lo + b.hi; return e.x + e.y;
}
// softmax over the lanes 0.. n - 1 and over the m after them
inline float weights(float v, int n, int m) {
  int l = L, a = l < n; float x = sub_group_reduce_max(a ? v : -1e30f), y = sub_group_reduce_max(!a && l < n + m ? v : -1e30f), z = 0, u = 0; v = native_exp((v - (a ? x : y)) * (1 / 48.f));
  LOOP for (int i = 0; i < n + m; i++) { float w = sub_group_broadcast(v, i); if (i < n) z += w; else u += w; } return v * native_recip(a ? z : u);
}
inline void softmax(float *a, int n) { float m = -1e30f, z = 0; for (int i = 0; i < n; i++) m = fmax(m, a[i]); for (int i = 0; i < n; i++) z += a[i] = exp((a[i] - m) / 48); for (int i = 0; i < n; i++) a[i] /= z; }
inline int third(int g, int ni) { return ni == 1 ? g : g * 21846 >> 16; }      /* g / ni for ni = 1 or 3: a real division is 1 KB of code */
inline float inv(float ss) { return rsqrt(ss / H + 1e-6f); }
#ifndef BIG
// Loop gates: x <- (1 - tanh f) x + tanh(g) m, where f and g are low-rank (64) functions of both, normalised. Three kernels, because the small matrices
// are quick to multiply but slow to wait for: `pre`/`route` leave x and m in GX [gate][t][2][H], gate_down spreads the 64 rows over threads, gate_up applies
SG kernel void gate_down(global const half *HB, global const float *GX, global const float *GS, global float *GZ, int i0, int ni) {
  int r = get_group_id(0), i = i0 + get_group_id(1) - third(get_group_id(1), ni) * ni, t = third(get_group_id(1), ni); global const half *d = HB + DOWN + (i * 64 + r) * 2 * H; global const float *x = GX + (i * MT + t) * 2 * H; float a = 0, b = 0;
  LOOP for (int c = 0; c < H; c += 256) { half8 u = RH8(d + c), v = RH8(d + c + 128), p = RH8(d + H + c), q = RH8(d + H + c + 128); a += sum8(F8(u) * RF8(x + c)) + sum8(F8(v) * RF8(x + c + 128)); b += sum8(F8(p) * RF8(x + H + c)) + sum8(F8(q) * RF8(x + H + c + 128)); }
  a = sub_group_reduce_add(a * GS[(i * MT + t) * 2] + b * GS[(i * MT + t) * 2 + 1]); if (!L) GZ[(i * MT + t) * 64 + r] = a;
}
// X (fp16, for rows16) and the same as 8-bit integers for rows4 at XI: word v * 16 + l of 128 columns has columns (v * 4 + b) * 16 + l; behind the row a scale per 48 columns, as the weights have
inline void rows_input(local float *S, global half *X, global char *XI, int s, float8 x) {
  int l = L, m = s / 6; WH8(X + s * 128, convert_half8(x)); float8 y = fabs(x); float4 z = fmax(y.lo, y.hi); z.lo = fmax(z.lo, z.hi); intel_sub_group_block_write((local uint *)(S + s * 16), as_uint(fmax(z.s0, z.s1))); barrier(CLK_LOCAL_MEM_FENCE);
  float b = 1e-9f; for (int k = 0; k < 6; k++) b = fmax(b, as_float(intel_sub_group_block_read((local const uint *)(S + (m * 6 + k) * 16)))); b /= 127; if (s % 6 == 0) intel_sub_group_block_write((global uint *)(XI + H + m * 64), as_uint(b));
  x = rint(x * native_recip(b)); intel_sub_group_block_write2((global uint *)(XI + s * 128), (uint2)(as_uint(convert_char4(x.lo)), as_uint(convert_char4(x.hi))));
}
// For the router as they are, for the experts as 8-bit integers in the order of the weights' bytes: column c * 256 + k * 64 + l * 4 + j is byte 32 k + 2 l + j / 2 of the
// low (j even) or high nibbles. A 32-bit lane of the GPU then holds columns with the same (column / 8) % 16: those share a scale, kept behind the row
inline void experts_input(local float *S, global half *X, global char *XE, int t, int s, float8 x) {
  // via local memory each lane gets the 8 neighbouring columns that share its scale: they become the bytes 0..3 of two of its words, even columns in the first, odd ones 128 bytes on
  int l = L; WH8(X + t * H + s * 128, convert_half8(x / XS)); local float *T = S + 18 * 16; intel_sub_group_block_write8((local uint *)(T + s * 128), as_uint8(x)); barrier(CLK_LOCAL_MEM_FENCE); T += s * 128 + l * 8;
  float4 u = vload4(0, T), v = vload4(1, T), a = fmax(fabs(u), fabs(v)); a.lo = fmax(a.lo, a.hi); intel_sub_group_block_write((local uint *)(S + s * 16), as_uint(fmax(a.s0, a.s1))); barrier(CLK_LOCAL_MEM_FENCE);
  float m = 1e-9f; LOOP for (int k = 0; k < 18; k++) m = fmax(m, as_float(intel_sub_group_block_read((local const uint *)(S + k * 16)))); m /= 127; if (!s) ((global float *)(XE + t * XEROW + H))[l] = m;
  global uint *d = (global uint *)(XE + t * XEROW + (s >> 1) * 256 + (s & 1) * 64) + (l >> 3) * 8 + (l & 7); m = native_recip(m); d[0] = as_uint(convert_char4(rint((float4)(u.s0, u.s2, v.s0, v.s2) * m))); d[32] = as_uint(convert_char4(rint((float4)(u.s1, u.s3, v.s1, v.s3) * m)));
}
// spread over all cores, 16 columns per thread: a single work group sits on one core and reads at only 14 GB/s
SG kernel void gate_up(global const half *HB, global float *GX, global const float *GZ, int i0, int ni) {
  int b = get_group_id(0), i = i0 + get_group_id(1) - third(get_group_id(1), ni) * ni, t = third(get_group_id(1), ni); global const half *w = HB + FG + i * 128 * H + b * 1024; float4 z = as_float4(intel_sub_group_block_read4((global const uint *)(GZ + (i * MT + t) * 64))); float z4[4] = {z.s0, z.s1, z.s2, z.s3}; float f = 0, g = 0;
#define UP(q, e) { float8 y = ZR(q, e); f += sum8(F8(RH8(w + (q * 16 + e) * 16)) * y); g += sum8(F8(RH8(w + 64 * H + (q * 16 + e) * 16)) * y); }
  LOOP for (int q = 0; q < 4; q++) { z.s0 = z4[q]; w += q ? 256 : 0; UP(0, 0) UP(0, 8) }
  global float *x = GX + (i * MT + t) * 2 * H + b * 16; intel_sub_group_block_write((global uint *)x, as_uint((1 - th(f)) * RF1(x) + th(g) * RF1(x + H)));
}
#endif
#ifdef BIG
// the same for large batches, four rows for four tokens per thread: the inputs of 128 tokens do not fit in the cache together, so read them a quarter as often. Same order of sums
#define ALL(i, n) __attribute__((opencl_unroll_hint(n))) for (int i = 0; i < (n); i++)
SG kernel void gate_down4(global const half *HB, global const float *GX, global const float *GS, global float *GZ, int i0, int ni) {
  int r = get_group_id(0) * 4, i = i0 + get_group_id(1) - third(get_group_id(1), ni) * ni, t = third(get_group_id(1), ni) * 4; float o[2][16];
  ALL(h, 2) { global const half *d = HB + DOWN + ((i * 64 + r) * 2 + h) * H; global const float *x = GX + ((i * MT + t) * 2 + h) * H; float a[16]; ALL(k, 16) a[k] = 0;
    LOOP for (int c = 0; c < H; c += 256) { float p[16]; { half8 u[4]; float8 v[4]; ALL(k, 4) u[k] = RH8(d + k * 2 * H + c); ALL(k, 4) v[k] = RF8(x + k * 2 * H + c); ALL(k, 16) p[k] = sum8(F8(u[k >> 2]) * v[k & 3]); }
      { half8 u[4]; float8 v[4]; ALL(k, 4) u[k] = RH8(d + k * 2 * H + c + 128); ALL(k, 4) v[k] = RF8(x + k * 2 * H + c + 128); ALL(k, 16) a[k] += p[k] + sum8(F8(u[k >> 2]) * v[k & 3]); } }
    ALL(k, 16) o[h][k] = a[k]; }
  ALL(k, 16) { int j = i * MT + t + (k & 3); float a = sub_group_reduce_add(o[0][k] * GS[j * 2] + o[1][k] * GS[j * 2 + 1]); if (!L) GZ[j * 64 + r + (k >> 2)] = a; }
}
SG kernel void gate_up4(global const half *HB, global float *GX, global const float *GZ, int i0, int ni) {
  int b = get_group_id(0), i = i0 + get_group_id(1) - third(get_group_id(1), ni) * ni, t = third(get_group_id(1), ni) * 4; global const half *w = HB + FG + i * 128 * H + b * 1024; float4 z4[4]; float f[4] = {0, 0, 0, 0}, g[4] = {0, 0, 0, 0}; ALL(k, 4) z4[k] = as_float4(intel_sub_group_block_read4((global const uint *)(GZ + (i * MT + t + k) * 64)));
#define UP4(q, e) { float8 u = F8(RH8(w + (q * 16 + e) * 16)), v = F8(RH8(w + 64 * H + (q * 16 + e) * 16)); ALL(k, 4) { float4 z = z4[k]; float8 y = ZR(q, e); f[k] += sum8(u * y); g[k] += sum8(v * y); } }
  UP4(0, 0) UP4(0, 8) UP4(1, 0) UP4(1, 8) UP4(2, 0) UP4(2, 8) UP4(3, 0) UP4(3, 8)
  ALL(k, 4) { global float *x = GX + (i * MT + t + k) * 2 * H + b * 16; intel_sub_group_block_write((global uint *)x, as_uint((1 - th(f[k])) * RF1(x) + th(g[k]) * RF1(x + H))); }
}
#endif
#ifndef BIG
SG kernel void gate_norm(global const float *FB, global const float *GX, global char *XI, global half *X, global char *XE, int i0, int ni, int full, local float *S) {
  int i = i0 + get_group_id(1) - third(get_group_id(1), ni) * ni, t = third(get_group_id(1), ni), s = get_sub_group_id(); float8 x = RF8(GX + (i * MT + t) * 2 * H + s * 128); x *= inv(total(S, sub_group_reduce_add(sum8(x * x)))) * RF8(FB + (i == 3 ? MLP_NORM : IN_NORM + (full ? i : 0) * H) + s * 128);
  if (i == 3) experts_input(S, X, XE, t, s, x); else rows_input(S, X + (i * MT + t) * H, XI + (i * MT + t) * XIROW, s, x / XS);
}
#define ST(i) ((i) * MT * H + t * H + s * 128)
// asks for small data the next kernels need while a big one keeps the memory busy anyway
SG kernel void fetch(global const float *HN, global const float *FB, global const half *HB, global const half *KC, global const half *VC, global const int *U, int4 blk, int4 cfg, int cap, int what, global int *no) {
  uint8 z = 0; int g = get_group_id(0), T = U[0], q = U[1] + T, n = 0, m = 1; global const char *p = (global const char *)FB + g * 8192;
  if (what == 0) { if (g < 27) n = 16; else { int id[8] = {blk.x, blk.y, blk.z, blk.w, cfg.y, cfg.z, cfg.w, cfg.y}, j = g - 27; if (j < 7 && T <= 8) { p = (global const char *)(HN + id[j] * MT * H); n = 18; m = T; } } }
  else if (g < 4) { p = (global const char *)(HB + RP + g * 4096); n = 16; } else { int j = g - 4, h = j & 7, b = j >> 4; p = (global const char *)(j & 8 ? VC : KC) + (h * (cap / 16) + b * 4) * KVB; if (b * 64 < min(q, 256)) n = 16; }
  LOOP for (int i = 0; i < n * m; i += 2) { uint8 a = intel_sub_group_block_read8((global const uint *)(p + i * 512)), b = intel_sub_group_block_read8((global const uint *)(p + i * 512 + 512)); z ^= a ^ b; }
  if (z.s0 + z.s1 + z.s2 + z.s3 + z.s4 + z.s5 + z.s6 + z.s7 == 0x12345678 && q < 0) no[0] = 1;
}
SG kernel void start(global const half *IN, global float *HS, global float *HN, local float *S) {
  int t = get_group_id(1), s = get_sub_group_id(); float8 x = F8(RH8(IN + t * H + s * 128)); float a[1] = {sum8(x * x)}; wsum(S, a, 1); WF8(HS + t * H + s * 128, x); WF8(HN + t * H + s * 128, x * inv(a[0]));
}
// The last 3 inputs of every convolution (what a restart at `pos` needs besides the caches) from the rings to M, or back into them. Per visit 4 rings of RR rows: 512, 512, H/2 and H/2 words
kernel void keep(global uint *R, global uint *M, int pos, int back) {
  int i = get_global_id(0), v = i / (3 * RING), k = i % (3 * RING), a = 0, w = 512; for (int t = 0; t < 4 && k >= 3 * w; t++) { a += w; k -= 3 * w; w = t < 1 ? 512 : H / 2; }
  global uint *r = R + ((long)v * RING + a) * RR + (pos - 1 - k / w & RR - 1) * w + k % w; if (back) *r = M[i]; else M[i] = *r;
}
// Residual attention: the mix of n earlier states (and of `part`, if `own`) by their products with q0; in loops also of the two message states with q1. For loops both go to GX with
// their scales to GS, else the mix comes back with its scale in *norm
inline float8 mix(global const float *HN, global const float *q0, global const float *q1, int4 blk, int4 cfg, int n, int own, float8 part, int loop, global float *GX, global float *GS, int i, int t, int s, local float *S, float *norm) {
  int l = L, m = n + own, id = l < cfg.x ? (l == 0 ? blk.x : l == 1 ? blk.y : l == 2 ? blk.z : blk.w) : cfg.y; id = l == m ? cfg.z : l == m + 1 ? cfg.w : id; float v = own ? sub_group_reduce_add(sum8(part * part)) : 0.f, pn = 1, u = 0; float8 x = 0; global float *g = GX + (i * MT + t) * 2 * H + s * 128;
  LOOP for (int p = 0; p <= loop; p++) { float8 q = RF8((p ? q1 : q0) + s * 128); if (own && !p) { float y = sub_group_reduce_add(sum8(part * q)); v = l == n ? y : v; }
    LOOP for (int k = p ? m : 0; k < (p ? m + 2 : n); k++) { float y = sub_group_reduce_add(sum8(RF8(HN + ST(sub_group_broadcast(id, k))) * q)); v = l == k ? y : v; } }
  v = total(S, v); if (own) { pn = inv(sub_group_broadcast(v, 15)); v = l == n ? v * pn : v; } v = weights(v, m, 2 * loop);
  LOOP for (int p = 0; p <= loop; p++) { x = 0; if (own && !p) x = sub_group_broadcast(v, n) * pn * part;
    LOOP for (int k = p ? m : 0; k < (p ? m + 2 : n); k++) x += sub_group_broadcast(v, k) * RF8(HN + ST(sub_group_broadcast(id, k)));
    float y = sub_group_reduce_add(sum8(x * x)); u = l == p ? y : u; if (loop) WF8(g + p * H, x); }
  u = inv(total(S, u)); if (loop && !s && l < 2) GS[(i * MT + t) * 2 + l] = u; *norm = sub_group_broadcast(u, 0); return x;
}
// residual attention, loop gates and norms -> matrix inputs X [query|key|value][t][H].  cfg = blocks before this visit, source state, message states 0 and 1
SG kernel void pre(global const float *HN, global const float *FB, global char *XI, global half *X, global float *GX, global float *GS, int4 blk, int4 cfg, int full, int loop, local float *S) {
  int ni = full || loop ? 3 : 1, t = third(get_group_id(1), ni), i = get_group_id(1) - t * ni, s = get_sub_group_id(); float n; float8 x = mix(HN, FB + ATTN_Q + (full ? i : 0) * H, FB + MSG_Q + i * H, blk, cfg, cfg.x + 1, 0, (float8)0, loop, GX, GS, i, t, s, S, &n);
  if (!loop) rows_input(S, X + (i * MT + t) * H, XI + (i * MT + t) * XIROW, s, x * n / XS * RF8(FB + IN_NORM + (full ? i : 0) * H + s * 128));
}
#endif
// Y [t][step] = X W' for INT4 rows with a scale per 48 columns (lane l over 3 blocks of 256): per 4 rows blocks of 4 x 128 bytes, then 4 x cols / 48 scales.
#define NIBZ(w, z) (NIB(w) * (half4)(z))
#define ROWS4(N, CV) { half a[4][N]; for (int r = 0; r < 4; r++) for (int j = 0; j < N; j++) a[r][j] = 0; \
  LOOP for (int m = 0; m < cols / 768; m++) { half z[4]; for (int r = 0; r < 4; r++) z[r] = RH1(sc + r * (cols / 48) + m * 16); \
    LOOP for (int c = m * 768; c < m * 768 + 768; c += 256) { ushort4 u[4]; half8 w[4]; for (int r = 0; r < 4; r++) u[r] = RW4(W + c * 2 + r * 128); \
      LOOP for (int h = 0; h < 2; h++) { for (int r = 0; r < 4; r++) { w[r] = (half8)(NIBZ(u[r] << (ushort4)6, z[r]), NIBZ(u[r] << (ushort4)2, z[r])); u[r] >>= (ushort4)8; } for (int j = 0; j < N; j++) { half8 x = RH8(x0 + (t + j) * cols + c + h * 128); for (int r = 0; r < 4; r++) a[r][j] = chain(w[r], x, a[r][j]); } } } } \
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
#define BS 4
// per token 136 pieces: 24 queries, 8 keys, 8 values, 24 rows of the distance bias
SG kernel void qkv(global const float *Y, global const float *SK, global const float *FB, global const half *HB, global half *Q, global half *KR, global half *VR, global half *KC, global half *VC, global float *B, global const int *U, int full, int cap) {
  int j = get_group_id(0), t = get_group_id(1), pos = U[1], p = pos + t, l = L; global const float *y = Y + t * ROWS;
  float tau = full && p >= FLOOR ? 1 + .1f * log((p + 1) / (float)FLOOR) : 1.f;      // global layers sharpen their attention in long contexts
  if (j < 24) { float8 q = RF8(y + j * 128); float n = sub_group_reduce_add(sum8(q * q)); q *= fmin(1.f, 22.627417f * rsqrt(n + 1e-9f)) * tau; float b = scale8(q); char8 y8 = convert_char8(rint(q * native_recip(b))); global uint *d = (global uint *)(Q + (t * 24 + j) * 128); intel_sub_group_block_write2(d, (uint2)(as_uint(y8.lo), as_uint(y8.hi))); intel_sub_group_block_write(d + 32, as_uint(b)); }
  else if (j < 40) { int v = j >= 32, h = (j - 24) & 7, o = (v ? R_V : R_K) + h * 128; global const float *Y0 = Y + o, *tap = FB + (v ? V_CONV : K_CONV) + h * 128; global half *R = (v ? VR : KR) + h * 128; float8 x = RF8(y + o), z = x;
    LOOP for (int k = 0; k < 4; k++) { float8 a = RF8(tap + k * 1024); if (full) a += SK[t * 88 + (v ? 56 : 24) + h * 4 + k]; z += a * PAST(Y0, ROWS, R, 1024, k); }
    WH8(R + (p & (RR - 1)) * 1024, convert_half8(x)); z *= full ? 1 / 3.f : 0.4472135955f; float n = sub_group_reduce_add(sum8(z * z)); int c = p % cap;
    global uchar *D = (global uchar *)(v ? VC : KC) + (h * (cap / 16) + c / 16) * KVB; int p16 = c & 15; z *= v ? rsqrt(n / 128 + 1e-12f) : fmin(1.f, 22.627417f * rsqrt(n + 1e-9f)); float b = scale8(z); char8 y8 = convert_char8(rint(z * native_recip(b))); if (!l) ((global float *)(D + 2048))[p16] = b;
    if (v) { uchar8 u = as_uchar8(y8); D += (p16 >> 2) * 64 + l * 4 + (p16 & 3); D[0] = u.s0; D[256] = u.s1; D[512] = u.s2; D[768] = u.s3; D[1024] = u.s4; D[1280] = u.s5; D[1536] = u.s6; D[1792] = u.s7; }
    else { global uint *d = (global uint *)D + l * 16 + p16; d[0] = as_uint(y8.lo); d[256] = as_uint(y8.hi); } }
  else { int h = (j - 40) / BS, part = (j - 40) % BS; float r = RF1(y + R_R + h * 16); r *= fmin(1.f, 8 * rsqrt(sub_group_reduce_add(r * r) + 1e-9f)) * tau;
    LOOP for (int c = max(part * (1024 / BS), max(0, 1023 - p) & ~127); c < (part + 1) * (1024 / BS); c += 128) { float8 a = 0;
      LOOP for (int k = 0; k < 16; k += 4) { half8 u[4]; for (int i = 0; i < 4; i++) u[i] = RH8(HB + RP + (k + i) * 1024 + c); for (int i = 0; i < 4; i++) a += sub_group_shuffle(r, k + i) * F8(u[i]); } WF8(B + (t * 24 + h) * 1056 + 16 + c, a); } }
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
int __builtin_IB_dp4a_su(int c, int a, uint b) __attribute__((const));
#define DOTU(s, a, b) s = __builtin_IB_dp4a_su(s, as_int(a), b);
#define RU8(p) intel_sub_group_block_read8((global const uint *)(p))
#define KD(N, k, c_, e) ALL(j, 3 * N) DOT(c[j], k.c_, sub_group_broadcast(z[j], e))      /* query after query, not column after column: a product must not wait for the one just before it */
#define K8N(N, k, e) KD(N, k, s0, e) KD(N, k, s1, e + 1) KD(N, k, s2, e + 2) KD(N, k, s3, e + 3) KD(N, k, s4, e + 4) KD(N, k, s5, e + 5) KD(N, k, s6, e + 6) KD(N, k, s7, e + 7)
#define W4 float2
#define W8 float
#define RV4(p) RU8(p)
#define RV8(p) RU4(p)
#define VP(m, i) (i == 0 ? v[m].s0 : i == 1 ? v[m].s1 : i == 2 ? v[m].s2 : v[m].s3)
#define VH(m, i) (i == 0 ? v[m].s4 : i == 1 ? v[m].s5 : i == 2 ? v[m].s6 : v[m].s7)
#define WB(j, i) sub_group_broadcast(w[((j) * 4 + i) / 16], ((j) * 4 + i) % 16)
#define ADD4(u) int2 x[3]; ALL(j, 3) x[j] = 0; ALL(i, 4) { ALL(j, 3) DOTU(x[j].s0, VP(m, i), WB(u * 3 + j, i)) ALL(j, 3) DOTU(x[j].s1, VH(m, i), WB(u * 3 + j, i)) }
#define ADD8(u) int x[3]; ALL(j, 3) x[j] = 0; ALL(i, 4) ALL(j, 3) DOTU(x[j], VP(m, i), WB(u * 3 + j, i))
#define WR4(p, o) intel_sub_group_block_write2((global uint *)(p), as_uint2(o));
#define WR8(p, o) intel_sub_group_block_write((global uint *)(p), as_uint(o));
#define CV4(x) convert_float2(x)
#define CV8(x) convert_float(x)
#define UV4 uint8
#define UV8 uint4
#define PSTEP 2176
#define EB(x) (((x) - 40) * 1.44269504f)
#define QSC (0.08838834764f * 1.44269504f)
// integer scores -> weights in 8 bits relative to the block's largest, that scale, and the block's sum. Blocks far back need neither mask nor distance bias
#define SCORES(N, TH) { float a[3 * N], x[24], y[24]; uchar b8[24]; ALL(j, 24) { x[j] = 0; y[j] = 0; b8[j] = 0; } int at0 = 1039 - q + d * 16; \
        if (full && at0 < 0) { ALL(j, 3 * N) a[j] = native_exp2(mad(convert_float(c[j]) * ks, qs[j], EB(0.f))); } \
        else ALL(u, N) { int at = at0 - u, p = d * 16 + l - q - u; float m = p > 0 || (!full && p < -1023) ? 0.f : 1.f, e[3] = {EB(0.f), EB(0.f), EB(0.f)}; if (at >= 0) { global const float *R = B + ((t + u) * 24 + g * 3) * 1056 + min(at, 1039); ALL(j, 3) e[j] = EB(RF1(R + j * 1056)); } \
          ALL(j, 3) a[u * 3 + j] = m * native_exp2(mad(convert_float(c[u * 3 + j]) * ks, qs[u * 3 + j], e[j])); } \
        ALL(j, 3 * N) { y[j] = sub_group_reduce_add(a[j]); a[j] *= vs; x[j] = fmax(sub_group_reduce_max(a[j]), 1e-30f); } \
        ALL(j, 3 * N) { b8[j] = convert_uchar(mad(a[j], 255 * native_recip(x[j]), .5f)); x[j] *= 1 / 255.f; } \
        ALL(i, WQ(N) / 16) intel_sub_group_block_write_uc4(S8 + (s * WQ(N) + i * 16) * 4, (uchar4)(b8[i * 4], b8[i * 4 + 1], b8[i * 4 + 2], b8[i * 4 + 3])); \
        ALL(i, (3 * N + 7) / 8) { *(local float8 *)(SF + s * 2 * FQ(N) + i * 8) = (float8)(x[i * 8], x[i * 8 + 1], x[i * 8 + 2], x[i * 8 + 3], x[i * 8 + 4], x[i * 8 + 5], x[i * 8 + 6], x[i * 8 + 7]); \
          *(local float8 *)(SF + (s * 2 + 1) * FQ(N) + i * 8) = (float8)(y[i * 8], y[i * 8 + 1], y[i * 8 + 2], y[i * 8 + 3], y[i * 8 + 4], y[i * 8 + 5], y[i * 8 + 6], y[i * 8 + 7]); } }
#define WQ(N) (12 * (N) + 15 & ~15)
#define FQ(N) (3 * (N) + 15 & ~15)
// Far back: a group of threads per head and strand, for N tokens together; groups with other tokens and the same blocks run side by side and share them in the GPU cache. Each thread scores one block of keys, then the values of all these blocks are added up, each thread its own columns
#define ATTNF(N, TH, KEEP, H2) SG kernel void attnf_##N(global const half *Q, global const uchar *KC, global const uchar *VC, global const float *B, global float *P, global const int *U, int full, int cap, local uint *S) { \
  int n_ = get_num_groups(1) / 8, k_ = get_group_id(0) + get_group_id(1) * 16, t = k_ % n_ * N, k = k_ / n_ & 15, g = k_ / n_ >> 4, s = get_sub_group_id(), l = L, q = U[1] + t, lo = full ? 0 : max(0, q - 1023), last = (q + N - 1) / 16; \
  W##TH o[3 * N]; float tot[FQ(N) / 16], qs[3 * N]; uint2 qk[KEEP ? 3 * N : 1]; ALL(i, FQ(N) / 16) tot[i] = 0; ALL(j, 3 * N) { int i = ((t + j / 3) * 24 + g * 3 + j % 3) * 128; o[j] = 0; qs[j] = sub_group_broadcast(RF1((global const float *)(Q + i) + 32), 0) * QSC; if (KEEP) qk[KEEP ? j : 0] = RU2(Q + i); } \
  global const uchar *K0 = KC + g * (cap / 16) * KVB, *V0 = VC + g * (cap / 16) * KVB; local uchar *S8 = (local uchar *)S; local float *SF = (local float *)(S + TH * WQ(N)); \
  LOOP for (int b = STRAND(lo, k); b <= last; b += TH * 16) { int d = b + s * 16, ph = d % (cap / 16) * KVB; UV##TH v[TH]; \
    if (d <= last) { int c[3 * N]; ALL(j, 3 * N) c[j] = 0; uint8 kk[H2 ? 2 : 4]; if (!H2) ALL(i, H2 ? 2 : 4) kk[i] = RU8(K0 + ph + i * 512); float ks = KS(K0 + ph), vs = KS(V0 + ph); \
      __attribute__((opencl_unroll_hint(H2 ? 1 : 2))) for (int h = 0; h < 2; h++) { uint z[3 * N]; ALL(j, 3 * N) z[j] = KEEP ? (h ? qk[KEEP ? j : 0].s1 : qk[KEEP ? j : 0].s0) : intel_sub_group_block_read((global const uint *)(Q + ((t + j / 3) * 24 + g * 3 + j % 3) * 128) + h * 16); \
        if (H2) ALL(i, 2) kk[i] = RU8(K0 + ph + h * 1024 + i * 512); K8N(N, kk[H2 ? 0 : h * 2], 0) K8N(N, kk[H2 ? 1 : h * 2 + 1], 8) } \
      SCORES(N, TH) } \
    barrier(CLK_LOCAL_MEM_FENCE); ALL(m, TH) if (b + m * 16 <= last) v[m] = RV##TH(V0 + (b + m * 16) % (cap / 16) * KVB + s * (2048 / TH)); \
    ALL(m, TH) if (b + m * 16 <= last) { uint w[WQ(N) / 16]; ALL(i, WQ(N) / 16) w[i] = intel_sub_group_block_read((local const uint *)S + m * WQ(N) + i * 16); float f[FQ(N) / 16]; ALL(i, FQ(N) / 16) { f[i] = as_float(intel_sub_group_block_read((local const uint *)SF + m * 2 * FQ(N) + i * 16)); tot[i] += as_float(intel_sub_group_block_read((local const uint *)SF + (m * 2 + 1) * FQ(N) + i * 16)); } \
      ALL(u, N) { ADD##TH(u) ALL(j, 3) o[u * 3 + j] += CV##TH(x[j]) * sub_group_broadcast(f[(u * 3 + j) / 16], (u * 3 + j) % 16); } } \
    barrier(CLK_LOCAL_MEM_FENCE); } \
  ALL(j, 3 * N) WR##TH(P + ((t + j / 3) * 24 + g * 3 + j % 3) * PSTEP + k * 128 + s * (128 / TH), o[j]) if (!s) ALL(i, FQ(N) / 16) { int j = i * 16 + l; if (j < 3 * N) P[((t + j / 3) * 24 + g * 3 + j % 3) * PSTEP + 2048 + k] = tot[i]; } }
ATTNF(1, 4, 1, 0) ATTNF(2, 8, 1, 0) ATTNF(4, 8, 1, 0) ATTNF(8, 8, 0, 0)
// the strands' sums added up in order, divided by the total and gated
SG kernel void attn_sum(global const float *P, global const float *SK, global const float *Y, global half *O) {
  int j = get_group_id(0), t = get_group_id(1); global const float *D = P + (t * 24 + j) * PSTEP; float8 o = 0; float z = exp(SK[t * 88 + j] - 40) + sub_group_reduce_add(RF1(D + 2048));
  LOOP for (int k = 0; k < 16; k += 4) { float8 x[4]; ALL(i, 4) x[i] = RF8(D + (k + i) * 128); ALL(i, 4) o += x[i]; } WH8(O + t * 3072 + j * 128, convert_half8(o * ((1 / z) / (1 + exp(-RF8(Y + t * ROWS + R_G + j * 128))))));
}
// Near: one token, 16 threads per head, a strand each. All keys of a block are requested before any is used
SG kernel void attn1(ATT_ARGS) {
  int g = get_group_id(1) & 7, t = get_group_id(1) >> 3, s = get_sub_group_id(), l = L, q = U[1] + t, lo = full ? 0 : max(0, q - 1023); uint2 qh[3]; float qs[3], tot[3] = {0, 0, 0}; ALL(j, 3) { int i = (t * 24 + g * 3 + j) * 128; qh[j] = RU2(Q + i); qs[j] = sub_group_broadcast(RF1((global const float *)(Q + i) + 32), 0) * QSC; }
  float8 o[3] = {0, 0, 0}; global const uchar *K0 = (global const uchar *)KC + g * (cap / 16) * KVB, *V0 = (global const uchar *)VC + g * (cap / 16) * KVB;
  LOOP for (int b = STRAND(lo, s); b <= q / 16; b += 16) { int ph = b % (cap / 16) * KVB, c[3] = {0, 0, 0}; uint w[3]; float f[3];
    { uint8 k[4]; ALL(i, 4) k[i] = RU8(K0 + ph + i * 512); float ks = KS(K0 + ph), vs = KS(V0 + ph); ALL(h, 2) { uint z[3]; ALL(j, 3) z[j] = h ? qh[j].s1 : qh[j].s0; K8N(1, k[h * 2], 0) K8N(1, k[h * 2 + 1], 8) }
      int at = 1039 - q + b * 16, p = b * 16 + l; float m = p < lo || p > q ? 0.f : 1.f; ALL(j, 3) { float e = EB(0.f); if (at >= 0) e = EB(RF1(B + (t * 24 + g * 3 + j) * 1056 + min(at, 1039))); float a = m * native_exp2(mad(convert_float(c[j]) * ks, qs[j], e)); tot[j] += sub_group_reduce_add(a); a *= vs; float x = fmax(sub_group_reduce_max(a), 1e-30f); f[j] = x * (1 / 255.f);
        uint y = convert_uint(convert_uchar(mad(a, 255 * native_recip(x), .5f))) << (8 * (l & 3)); y |= intel_sub_group_shuffle_xor(y, 1); w[j] = y | intel_sub_group_shuffle_xor(y, 2); } }
    uint8 v[4]; ALL(i, 4) v[i] = RU8(V0 + ph + i * 512);
    int8 x[3]; ALL(j, 3) x[j] = 0;
#define D2(c, n, u) ALL(j, 3) DOTU(x[j].s##c, VP(n, i), sub_group_broadcast(w[j], i * 4)) ALL(j, 3) DOTU(x[j].s##u, VH(n, i), sub_group_broadcast(w[j], i * 4))
    ALL(i, 4) { D2(0, 0, 1) D2(2, 1, 3) D2(4, 2, 5) D2(6, 3, 7) } ALL(j, 3) o[j] += F8(x[j]) * f[j]; }
  ALL(j, 3) { intel_sub_group_block_write8((local uint *)(S + s * 384 + j * 128), as_uint8(o[j])); if (!l) S[6144 + j * 16 + s] = tot[j]; } barrier(CLK_LOCAL_MEM_FENCE);
  ALL(j, 3) tot[j] = 1 / (exp(SK[t * 88 + g * 3 + j] - 40) + sub_group_reduce_add(as_float(intel_sub_group_block_read((local const uint *)(S + 6144 + j * 16)))));
  for (int c = s; c < 24; c += 16) { float v = 0; for (int k = 0; k < 16; k++) v += as_float(intel_sub_group_block_read((local const uint *)(S + k * 384 + c * 16))); int d = (g * 3 + c / 8) * 128 + (c & 7) * 16 + l; O[t * 3072 + d] = convert_half(v * (tot[c / 8] / (1 + exp(-Y[t * ROWS + R_G + d])))); }
}
// Near, many tokens: 4 threads per head for four tokens, which take the strands one after another
SG kernel void attn4(global const half *Q, global const uchar *KC, global const uchar *VC, global const float *B, global const float *SK, global const float *Y, global half *O, global const int *U, int full, int cap, local uint *S) {
  int n = get_num_groups(1) / 8, g = get_group_id(1) / n, t = get_group_id(1) % n * 4, s = get_sub_group_id(), l = L, q = U[1] + t, lo = full ? 0 : max(0, q - 1023), last = (q + 3) / 16; float2 sum[12]; float qs[12]; ALL(j, 12) { sum[j] = 0; qs[j] = sub_group_broadcast(RF1((global const float *)(Q + ((t + j / 3) * 24 + g * 3 + j % 3) * 128) + 32), 0) * QSC; }
  global const uchar *K0 = KC + g * (cap / 16) * KVB, *V0 = VC + g * (cap / 16) * KVB; local uchar *S8 = (local uchar *)S; local float *SF = (local float *)(S + 4 * WQ(4)), *ST_ = (local float *)(S + 384);
  LOOP for (int k = 0; k < 16; k++) { float2 o[12]; float tot = 0; ALL(j, 12) o[j] = 0;
    LOOP for (int b = STRAND(lo, k); b <= last; b += 64) { int d = b + s * 16, ph = d % (cap / 16) * KVB; uint8 v[2];
      if (d <= last) { int c[12]; ALL(j, 12) c[j] = 0; float ks = KS(K0 + ph), vs = KS(V0 + ph);
        LOOP for (int h = 0; h < 2; h++) { uint z[12]; ALL(j, 12) z[j] = intel_sub_group_block_read((global const uint *)(Q + ((t + j / 3) * 24 + g * 3 + j % 3) * 128) + h * 16); uint8 k0 = RU8(K0 + ph + h * 1024), k1 = RU8(K0 + ph + h * 1024 + 512); K8N(4, k0, 0) K8N(4, k1, 8) }
        SCORES(4, 4) }
      barrier(CLK_LOCAL_MEM_FENCE);
      LOOP for (int m2 = 0; m2 < 4; m2 += 2) { ALL(m, 2) if (b + (m2 + m) * 16 <= last) v[m] = RU8(V0 + (b + (m2 + m) * 16) % (cap / 16) * KVB + s * 512);
        ALL(m, 2) if (b + (m2 + m) * 16 <= last) { local const uint *Sm = (local const uint *)S + (m2 + m) * 48, *Fm = (local const uint *)SF + (m2 + m) * 32; uint w[3]; ALL(i, 3) w[i] = intel_sub_group_block_read(Sm + i * 16); float f[1] = {as_float(intel_sub_group_block_read(Fm))}; tot += as_float(intel_sub_group_block_read(Fm + 16)); ALL(u, 4) { ADD4(u) ALL(j, 3) o[u * 3 + j] += CV4(x[j]) * sub_group_broadcast(f[0], u * 3 + j); } } }
      barrier(CLK_LOCAL_MEM_FENCE); }
    ALL(j, 12) sum[j] += o[j]; if (!s) intel_sub_group_block_write((local uint *)ST_ + k * 16, as_uint(tot)); }
  barrier(CLK_LOCAL_MEM_FENCE);
  ALL(j, 12) { int u = t + j / 3, d = (g * 3 + j % 3) * 128 + s * 32; float z = exp(SK[u * 88 + g * 3 + j % 3] - 40) + sub_group_reduce_add(ST_[l * 16 + j]); float2 y = as_float2(intel_sub_group_block_read2((global const uint *)(Y + u * ROWS + R_G + d))); intel_sub_group_block_write_us2((global ushort *)(O + u * 3072 + d), as_ushort2(convert_half2(sum[j] * ((1 / z) / (1 + exp(-y)))))); }
}
#endif
#ifndef BIG
// attention output -> residual part, then the expert input
SG kernel void route(global const float *HS, global const float *HN, global const float *FB, global const float *AY, global half *AR, global float *PART, global half *X, global char *XE, global float *GX, global float *GS, global const int *U, int4 blk, int4 cfg, int bound, int loop, local float *S) {
  int t = get_group_id(1), s = get_sub_group_id(), pos = U[1]; float n;
  float8 x = RF8(AY + t * H + s * 128), part = x; global const float *Y0 = AY + s * 128; global half *R = AR + s * 128; LOOP for (int k = 0; k < 4; k++) part += RF8(FB + ATTN_CONV + k * H + s * 128) * PAST(Y0, H, R, H, k);
  WH8(R + ((pos + t) & (RR - 1)) * H, convert_half8(x)); part *= 0.4472135955f; if (!bound) part += RF8(HS + ST(cfg.y)); WF8(PART + t * H + s * 128, part);
  x = mix(HN, FB + MLP_Q, FB + MSG_Q + 3 * H, blk, cfg, cfg.x + bound, 1, part, loop, GX, GS, 3, t, s, S, &n); if (!loop) experts_input(S, X, XE, t, s, x * n * RF8(FB + MLP_NORM + s * 128));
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
  if (!l && U[0] == 1) { P[0] = 8; P[1] = 0; P[2] = THREADS; for (int k = 0; k < 8; k++) { P[8 + 3 * k] = ex[k]; P[9 + 3 * k] = k; P[10 + 3 * k] = 1; P[400 + k] = k; } }      // one token: no need for plan()
}
// (token, choice) pairs grouped by expert. P: [0] experts, [1] [2] work counters, [8 + 3e] expert, first pair, pairs; [400..] the pairs
// the same for large batches by counting, the most popular expert first: the order of an expert's pairs is left to chance, which changes nothing (whole numbers, and every pair has its own output)
SG kernel void plan_many(global const int *ID, global int *P, global const int *U, local int *S) {      // S: 128 counts, 128 offsets, 2 x 8 sums
  int n = U[0] * 8, s = get_sub_group_id(), l = L, me = s * 16 + l, id[2], at[2]; if (s < 8) S[me] = 0; barrier(CLK_LOCAL_MEM_FENCE);
  for (int h = 0; h < 2; h++) { int j = me + h * (int)get_local_size(0); id[h] = j < n ? ID[j] : -1; if (j < n) at[h] = atomic_inc((local volatile int *)S + id[h]); } barrier(CLK_LOCAL_MEM_FENCE);
  int v = s < 8 ? S[me] : 0, a = sub_group_reduce_add(v), b = sub_group_reduce_add((int)(v > 0)); if (s < 8 && !l) { S[256 + s] = a; S[264 + s] = b; } barrier(CLK_LOCAL_MEM_FENCE);
  if (s < 8) { int o = sub_group_scan_exclusive_add(v), u = 0, all = 0; for (int k = 0; k < 8; k++) { all += S[264 + k]; if (k < s) o += S[256 + k]; } if (v) LOOP for (int k = 0; k < 128; k++) { int w = S[k]; u += w > v || (w == v && k < me); }
    S[128 + me] = o; if (v) { P[8 + 3 * u] = me; P[9 + 3 * u] = o; P[10 + 3 * u] = v; } if (!me) { P[0] = all; P[1] = P[2] = 0; } }
  barrier(CLK_LOCAL_MEM_FENCE); for (int h = 0; h < 2; h++) if (id[h] >= 0) P[400 + S[128 + id[h]] + at[h]] = me + h * (int)get_local_size(0);
}
SG kernel void plan(global const int *ID, global int *P, global const int *U, local volatile uint *seen) {
  int n = U[0] * 8, s = get_sub_group_id(), me = s * 16 + L; if (!s && L < 4) seen[L] = 0; barrier(CLK_LOCAL_MEM_FENCE);
  int id = me < n ? ID[me] : 999, below = 0, same = 0, before = 0; if (me < n) atomic_or(seen + (id >> 5), 1u << (id & 31)); barrier(CLK_LOCAL_MEM_FENCE);
  LOOP for (int b = 0; b < n; b += 16) { int v = as_int(intel_sub_group_block_read((global const uint *)(ID + b))); if (b + 16 > n) v = b + L < n ? v : 1000;
    LOOP for (int o = 0; o < 16; o++) { int w = sub_group_broadcast(v, o); below += w < id; int q = w == id; same += q; before += q & (b + o < me); } }
  int u = 0, all = 0; for (int k = 0; k < 4; k++) { uint m = seen[k]; all += popcount(m); u += popcount(k < id >> 5 ? m : k == id >> 5 ? m & ((1u << (id & 31)) - 1) : 0u); }
  if (me < n) { P[400 + below + before] = me; if (!before) { P[8 + 3 * u] = id; P[9 + 3 * u] = below; P[10 + 3 * u] = same; } } if (!me) { P[0] = all; P[1] = P[DONE] = 0; P[2] = THREADS; }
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
// The sums over the lanes of n = 16, 8 or 4 numbers at once, one per lane of the result (again and again if n < 16), added in the order of sub_group_reduce_add. One at a time, every instruction waits for the
// one before it, and so do the activations: that took longer than a pass's multiplications. Two vectors become one: the upper half of each is added to its lower half, then the upper quarters, ..
#define FOLD(k, lo, hi) for (int i = 0; i < max(1, n >> k); i++) { float c, a = v[2 * i], b = v[n >> (k - 1) > 1 ? 2 * i + 1 : 0]; __asm__("add (M1_NM, 8) %0(0,0)<1> %1(0,0)" lo " %1" hi "\nadd (M1_NM, 8) %0(1,0)<1> %2(0,0)" lo " %2" hi : "=rw"(c) : "rw"(a), "rw"(b)); v[i] = c; }
inline float sums(float *v, int n) { FOLD(1, "<1;1,0>", "(1,0)<1;1,0>") FOLD(2, "<8;4,1>", "(0,4)<8;4,1>") FOLD(3, "<4;2,1>", "(0,2)<4;2,1>") FOLD(4, "<2;1,0>", "(0,1)<2;1,0>") return v[0]; }
#define AT(x, j) sub_group_broadcast(x, j)
// `up` for N pairs: lane 2 j + i is row i of pair j; the pairs and their inputs' places are one vector too
#define XM(j) RU4(XE + AT(xo, 2 * (j)) + c * 256)
#define UPM(N, N0, MORE) { int a[4][N], p = P[400 + q[1] + k + min((int)L >> 1, n - 1)], xo = (p >> 3) * XEROW; ZERO(4, N) TIMES(4, 0, 0, 9, XM, N0, MORE) float v[32], ga, up; \
  ALL(j, N) { float z = RF1(XE + AT(xo, 2 * j) + H) / 16; ALL(i, 4) v[(i >> 1) * 2 * N + 2 * j + (i & 1)] = convert_float(a[i][j]) * z; } \
  ga = sums(v, min(16, 4 * N)); if (N == 8) up = sums(v + 16, 16); else up = intel_sub_group_shuffle_down(ga, ga, 2 * N & 15); ga *= s1; up *= s2; if (N == 8 || L < 2 * N) ZE[p * I + ZAT(r) + (L & 1) * 64] = ACT(ga, up); }
#define EACH(k1, k2, k4, k8) for (int k = 0; k < q[2]; k += 8) { int n = q[2] - k; if (n == 1) k1 else if (n == 2) k2 else if (n <= 4) k4 else k8 }
// Popular experts keep the arithmetic busy and rare ones the memory; one after the other they take turns, and each waits for the other. So FRONT of an engine's 4 threads begin with the most popular expert
// and the others with the rarest, until they meet. One counter for both ends: the upper 15 bits count pieces from the front, the lower 17 from the back
#ifndef FRONT
#define FRONT 2
#endif
uint __builtin_IB_eu_thread_id(void);
#define ENDS int ne = P[0], back = (__builtin_IB_eu_thread_id() & 3) >= FRONT;
#define TAKE(counter, per, base) int v_ = 0; if (!L) v_ = atomic_add(P + counter, back ? 1 : 1 << 17); v_ = sub_group_broadcast(v_, 0); int f_ = (uint)v_ >> 17, b_ = v_ & 0x1FFFF; if (f_ + b_ >= ne * (per)) return; \
  int c = back ? ne * (per) - 1 - b_ : f_, e = c / (per), at = c % (per); if (f_ > 30000) back = 1; int q[3] = {P[8 + 3 * e], P[9 + 3 * e], P[10 + 3 * e]}; global const uchar *W = EW + (long)q[0] * EXPERT + base + at * PIECE;
SG kernel void upm(global const uchar *EW, global const half *ES, global const char *XE, global half *ZE, global int *P) {
  ENDS for (;;) { TAKE(1, I / 2, 0) int r = at * 2; global const half *sc = ES + q[0] * 2 * H + r + (L & 1); float s1 = convert_float(sc[0]), s2 = convert_float(sc[I]); EACH(UPM(1, 1, ), UPM(2, 2, ), UPM(4, 4, ), UPM(8, 8, )) }
}
#endif
#define ZROW 1216
#ifndef BIG
// activations -> 8-bit inputs of `down`, with a scale per lane (72 columns)
SG kernel void act(global const half *ZE, global char *ZI) {
  int k = get_group_id(0) + get_group_id(1) * 8; global char *d = ZI + k * ZROW; global const half *z = ZE + k * I; half8 m = 2e-3h;
  LOOP for (int c = 0; c < 1152; c += 384) { half8 x[3]; for (int i = 0; i < 3; i++) x[i] = RH8(z + c + i * 128); for (int i = 0; i < 3; i++) m = fmax(m, fabs(x[i])); }
  half4 m4 = fmax(m.lo, m.hi); m4.lo = fmax(m4.lo, m4.hi); half h_ = fmax(m4.s0, m4.s1); float b = h_; b /= 127; half q = 127 / h_ * .9995f; intel_sub_group_block_write((global uint *)(d + I), as_uint(b));
  LOOP for (int c = 0; c < 1152; c += 384) { half8 x[3]; for (int i = 0; i < 3; i++) x[i] = RH8(z + c + i * 128); for (int i = 0; i < 3; i++) { half8 y = rint(x[i] * (half8)q); intel_sub_group_block_write2((global uint *)(d + c + i * 128), (uint2)(as_uint(convert_char4(y.lo)), as_uint(convert_char4(y.hi)))); } }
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
#define XDM(j) RU2(ZI + AT(zo, j) + c * 128)
#define ALSOM(R, A, B) { uint2 x[B - A]; for (int j = A; j < B; j++) x[j - A] = XDM(j); DOTD(R, A, B) }
#define DOWNM(N, N0, MORE) { int a[8][N], p = P[400 + q[1] + k + min((int)L & 7, n - 1)], zo = p * ZROW; ZERO(8, N) \
  LOOP for (int c = 0; c < 9; c++) { uint2 u[4], w[4]; for (int i = 0; i < 4; i++) u[i] = RU2(W + c * 512 + i * 128); uint2 x[N0]; for (int j = 0; j < N0; j++) x[j] = XDM(j); UNPACK(4) DOTD(8, 0, N0) MORE } \
  float v[8 * N]; ALL(j, N) { float z = RF1(ZI + AT(zo, j) + I); ALL(i, 8) v[j * 8 + i] = convert_float(a[i][j]) * z; } \
  ALL(m, (N + 1) / 2) { float y = sums(v + m * 16, N == 1 ? 8 : 16) * s1; YE[(L < 8 || N == 1 ? AT(p, 2 * m) : AT(p, 2 * m + 1)) * H + r + (L & 7)] = y; } }
SG kernel void downm(global const uchar *EW, global const half *ES, global const char *ZI, global float *YE, global int *P) {
  ENDS for (;;) { TAKE(2, H / 8, 2654208) int r = at * 8; float s1 = convert_float(ES[q[0] * 2 * H + H + r + (L & 7)]); EACH(DOWNM(1, 1, ), DOWNM(2, 2, ), DOWNM(4, 4, ), DOWNM(8, 4, ALSOM(8, 4, 8))) }
}
#else
// Up to 8 tokens: up, activations and down in one kernel. A barrier between them would leave the memory idle three times per layer visit: until the last thread has ended, the next ones have started
// and their first weights have come. Pieces are handed out in the order of the experts, so the activations a `down` piece needs are nearly always long there.
// How a thread knows: an activation not calculated yet reads as NONE, which no result can be (every `up` piece writes NONE into the other buffer, ZN, for the next visit). P[FLAG + pair] is the visit whose
// 8-bit activations are ready, P[DONE] how many pairs are. Waiting threads look with plain loads past L1: atomics on the line of the work counters made everything 6% slower. An acquire fence where nothing
// old can be in L1 costs 5%, because it empties L1 for all threads of the core.
// Nothing depends on how threads are scheduled: after LONG looks a thread calculates what is missing itself (exp/pmu/b_fault.py)
#define NONE 0x7FFF
#define LONG 2000
#define FLAG 2448
#define BACK 2
#define ACQUIRE atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
#define RELEASE atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
uint __builtin_IB_lsc_load_global_uint(const global uint *base, int off, int cache);
#define PEEK(p, v) { int v_ = 0; if (!L) v_ = __builtin_IB_lsc_load_global_uint((const global uint *)(p), 0, 2); v = sub_group_broadcast(v_, 0); }
#define CLEAR(p) ZN[(p) * I + ZAT(r)] = ZN[(p) * I + ZAT(r + 1)] = as_half((ushort)NONE);
// largest activation of each lane (72 columns) of a pair as bits; NONE: not all there yet
inline ushort top9(global const half *Z) {
  ushort8 y[9]; for (int c = 0; c < 9; c++) y[c] = intel_sub_group_block_read_us8((global const ushort *)(Z + c * 128)); ushort8 m = 0; for (int c = 0; c < 9; c++) m = max(m, y[c] & (ushort8)0x7FFF); ushort4 z = max(m.lo, m.hi); z.lo = max(z.lo, z.hi); return max(z.s0, z.s1);
}
// expert id, pair at place j of the list: waits until the pair's activations are complete; MISSING: the rows a thread that has waited too long calculates itself
inline ushort complete(global const uchar *EW, global const half *ES, global const char *XE, global half *ZE, global const int *P, int id, int j) {
  global const half *Z = ZE + P[400 + j] * I; ushort top; LOOP for (int i = 0;; i++) { top = top9(Z); if (sub_group_reduce_max(convert_uint(top)) < NONE) return max(top, as_ushort(2e-3h));
    if (i >= LONG) { int q[3] = {id, j, 1}, k = 0; global const half *sc = ES + id * 2 * H; LOOP for (int m = 0; m < I / 2; m++) if (as_ushort(Z[ZAT(m * 2)]) == NONE || as_ushort(Z[ZAT(m * 2 + 1)]) == NONE) { int r = m * 2; global const uchar *W = EW + (long)id * EXPERT + m * PIECE; UPN(1, 1, ) } }
    ACQUIRE }
}
#define SCALES half h_ = as_half(top), q_ = 127 / h_ * .9995f; float b = h_; b /= 127;      /* 8 bits with a scale per lane, as `act` */
#define BYTES(y, c) half8 y = rint(RH8(Z + (c) * 128) * (half8)q_); uint2 y##b = (uint2)(as_uint(convert_char4(y.lo)), as_uint(convert_char4(y.hi)));
inline void ready(global const uchar *EW, global const half *ES, global const char *XE, global half *ZE, global char *ZI, global int *P, global const int *ID, int j, int stamp) {
  int p = P[400 + j]; global const half *Z = ZE + p * I; global char *d = ZI + p * ZROW; ushort top = complete(EW, ES, XE, ZE, P, ID[p], j); SCALES intel_sub_group_block_write((global uint *)(d + I), as_uint(b));
  LOOP for (int c = 0; c < 9; c++) { BYTES(y, c) intel_sub_group_block_write2((global uint *)(d + c * 128), yb); }
  RELEASE if (!L && atomic_xchg(P + FLAG + p, stamp) != stamp) atomic_inc(P + DONE);
}
#define READY(j) ready(EW, ES, XE, ZE, ZI, P, ID, j, stamp);
#define EXPERT_OF(c, per) int e = (c) / (per), at = (c) % (per); if (e >= ne) break; int q[3] = {P[8 + 3 * e], P[9 + 3 * e], P[10 + 3 * e]}, k = 0, n = q[2];
// Whoever begins an expert also does the activations of the one BACK before it. The number with which a thread learns that `up` is over is its own: with it, it takes one of the last pairs and its first `down` piece
#define EXPERTS(NAME, UPS, DOWNS) SG kernel void NAME(global const uchar *EW, global const half *ES, global const char *XE, global half *ZE, global half *ZN, global char *ZI, global float *YE, global int *P, int stamp, global const int *U, global const int *ID) { \
  int ne = P[0], np = U[0] * 8, turn, seen = -1, all = 0; \
  LOOP for (;;) { int c = claim(P + 1); turn = c - ne * (I / 2); EXPERT_OF(c, I / 2) int r = at * 2; global const uchar *W = EW + (long)q[0] * EXPERT + at * PIECE; global const half *sc = ES + q[0] * 2 * H; UPS \
    if (!L) for (int i = 0; i < n; i++) CLEAR(P[400 + q[1] + i]) if (e >= BACK && at < P[10 + 3 * (e - BACK)]) READY(P[9 + 3 * (e - BACK)] + at) } \
  int rest = P[9 + 3 * max(0, ne - BACK)] + turn; if (rest < np) READY(rest) \
  LOOP for (int c = turn;; c = claim(P + 2)) { EXPERT_OF(c, H / 8) int r = at * 8; global const uchar *W = EW + (long)q[0] * EXPERT + 2654208 + at * PIECE; global const half *sc = ES + q[0] * 2 * H + H; \
    if (!all && c != turn) { PEEK(P + DONE, all) all = all == np; } \
    if (!all && e != seen) { LOOP for (int i = 0; i < n; i++) { int v; LOOP for (int w = 0;; w++) { PEEK(P + FLAG + P[400 + q[1] + i], v) if (v == stamp) break; if (w >= LONG) { READY(q[1] + i) break; } } } seen = e; } \
    DOWNS } }
#define D4 { DOWNN(4, 4, 0, 4, ) DOWNN(4, 4, 4, 4, ) }
#define D8 { DOWNN(8, 4, 0, 4, ALSOD(4, 4, 8)) DOWNN(8, 4, 4, 4, ALSOD(4, 4, 8)) }
EXPERTS(experts2, if (n == 1) UPN(1, 1, ) else UPN(2, 2, ), if (n == 1) DOWNN(1, 8, 0, 1, ) else DOWNN(2, 8, 0, 2, ))
EXPERTS(experts4, if (n == 1) UPN(1, 1, ) else if (n == 2) UPN(2, 2, ) else UPN(4, 3, ALSO(4, XU, 3, 4)), if (n == 1) DOWNN(1, 8, 0, 1, ) else if (n == 2) DOWNN(2, 8, 0, 2, ) else D4)
EXPERTS(experts8, if (n == 1) UPN(1, 1, ) else if (n == 2) UPN(2, 2, ) else if (n <= 4) UPN(4, 3, ALSO(4, XU, 3, 4)) else UPN(8, 3, ALSO(4, XU, 3, 6) ALSO(4, XU, 6, 8)), if (n == 1) DOWNN(1, 8, 0, 1, ) else if (n == 2) DOWNN(2, 8, 0, 2, ) else if (n <= 4) D4 else D8)
// A single token, which is most of the time when guessing does not pay: 8 experts with one pair each, and every `down` piece does the activations itself, which needs no flags
SG kernel void experts1(global const uchar *EW, global const half *ES, global const char *XE, global half *ZE, global half *ZN, global float *YE, global int *P) {
  int ne = 8, turn; LOOP for (;;) { int c = claim(P + 1); turn = c - ne * (I / 2); EXPERT_OF(c, I / 2) int r = at * 2; global const uchar *W = EW + (long)q[0] * EXPERT + at * PIECE; global const half *sc = ES + q[0] * 2 * H; UPN(1, 1, ) if (!L) CLEAR(q[1]) }
  LOOP for (int c = turn;; c = claim(P + 2)) { EXPERT_OF(c, H / 8) int r = at * 8, a[8][1]; global const uchar *W = EW + (long)q[0] * EXPERT + 2654208 + at * PIECE; global const half *sc = ES + q[0] * 2 * H + H, *Z = ZE + q[1] * I; ushort top = complete(EW, ES, XE, ZE, P, q[0], q[1]); SCALES
    ZERO(8, 1) LOOP for (int c = 0; c < 9; c++) { uint2 u[4], w[4]; for (int i = 0; i < 4; i++) u[i] = RU2(W + c * 512 + i * 128); BYTES(y, c) uint2 x[1] = {yb}; UNPACK(4) DOTD(8, 0, 1) }
    for (int i = 0; i < 8; i++) { float v = sub_group_reduce_add(convert_float(a[i][0]) * b) * convert_float(sc[r + i]); if (!L) YE[q[1] * H + r + i] = v; } }
}
// before the first visit: no activations and no flags from the batch before
SG kernel void wipe(global half *Z, global int *P) { int p = get_group_id(1); WH8(Z + get_group_id(0) * 128 + p * I, as_half8((ushort8)NONE)); if (!L) P[FLAG + p] = 0; }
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
