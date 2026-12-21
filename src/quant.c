// AVX2 kernels: decode Inkling's NVFP4 / MXFP8 experts to fp32, fit symmetric INT4 with (weighted) MSE-optimal scales.
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
static const float LV[16] = {0,.5f,1,1.5f,2,3,4,6,-0.f,-.5f,-1,-1.5f,-2,-3,-4,-6};
static float e4m3_(uint8_t b) { int s = b >> 7, e = (b >> 3) & 15, m = b & 7; float v = e ? ldexpf(1 + m / 8.f, e - 7) : ldexpf(m / 8.f, -6); return s ? -v : v; }
static float E4[256]; __attribute__((constructor)) static void init(void) { for (int i = 0; i < 256; i++) E4[i] = e4m3_(i); }
#define e4m3(i) E4[i]
// codes: rows*cols/2 bytes (even element = low nibble); scale: one E4M3 byte per 16 values
void nvfp4_decode(const uint8_t *c, const uint8_t *sc, float factor, long rows, long cols, float *out) {
  float T[256]; for (int i = 0; i < 256; i++) T[i] = e4m3(i) * factor;
  __m256 lo = _mm256_loadu_ps(LV), sg = _mm256_set1_ps(-0.f); __m256i m7 = _mm256_set1_epi32(7);
  for (long b = 0; b < rows * cols / 16; b++) {
    __m256 s = _mm256_set1_ps(T[sc[b]]); uint64_t q; memcpy(&q, c + b * 8, 8);
    for (int h = 0; h < 2; h++) {
      uint32_t w = (uint32_t)(q >> (32 * h));
      __m256i n = _mm256_srlv_epi32(_mm256_set1_epi32(w), _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28));
      __m256 v = _mm256_permutevar8x32_ps(lo, _mm256_and_si256(n, m7));
      __m256 g = _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(n, 28)), sg);
      _mm256_storeu_ps(out + b * 16 + h * 8, _mm256_mul_ps(_mm256_xor_ps(v, g), s));
    }
  }
}
void mxfp8_decode(const uint8_t *c, const uint8_t *sc, long rows, long cols, float *out) {
  float T[256]; for (int i = 0; i < 256; i++) T[i] = e4m3(i);
  for (long b = 0; b < rows * cols / 32; b++) { float s = ldexpf(1.f, (int)sc[b] - 127); for (int i = 0; i < 32; i++) out[b * 32 + i] = T[c[b * 32 + i]] * s; }
}
static inline float hsum(__m256 v) { __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)); a = _mm_hadd_ps(a, a); return _mm_cvtss_f32(_mm_hadd_ps(a, a)); }
// q: int8 out (may be NULL), s: one scale per group, w: per-column importance or NULL, dq: dequantized out (may be NULL). qmax 7 -> INT4, 127 -> INT8
void fit_sym(const float *x, long rows, long cols, long group, const float *w, int qmax, int steps, int8_t *q, float *s, float *dq) {
  __m256 lo = _mm256_set1_ps(-(float)qmax - 1), hi = _mm256_set1_ps(qmax), ab = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  for (long r = 0; r < rows; r++) for (long g = 0; g < cols / group; g++) {
    const float *p = x + r * cols + g * group, *iw = w ? w + g * group : 0; __m256 mx = _mm256_setzero_ps();
    for (long i = 0; i < group; i += 8) mx = _mm256_max_ps(mx, _mm256_and_ps(_mm256_loadu_ps(p + i), ab));
    float t[8], m = 0; _mm256_storeu_ps(t, mx); for (int i = 0; i < 8; i++) if (t[i] > m) m = t[i];
    float best = -1, bs = m > 0 ? m / qmax : 1;
    for (int k = 0; k < steps && m > 0; k++) {              // maximise (sum wxq)^2 / sum wqq  == least weighted squared error
      __m256 is = _mm256_set1_ps(qmax / (m * (1 - k * (qmax > 7 ? .02f : .75f / steps)))), a = _mm256_setzero_ps(), b = a;
      for (long i = 0; i < group; i += 8) {
        __m256 v = _mm256_loadu_ps(p + i), n = _mm256_max_ps(lo, _mm256_min_ps(hi, _mm256_round_ps(_mm256_mul_ps(v, is), 8)));
        __m256 wn = iw ? _mm256_mul_ps(n, _mm256_loadu_ps(iw + i)) : n;
        a = _mm256_fmadd_ps(wn, v, a); b = _mm256_fmadd_ps(wn, n, b);
      }
      float A = hsum(a), BB = hsum(b); if (BB > 0 && A * A / BB > best) { best = A * A / BB; bs = A / BB; }
    }
    s[r * (cols / group) + g] = bs; __m256 is = _mm256_set1_ps(1 / bs), vs = _mm256_set1_ps(bs);
    for (long i = 0; i < group; i += 8) {
      __m256 n = _mm256_max_ps(lo, _mm256_min_ps(hi, _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(p + i), is), 8)));
      if (dq) _mm256_storeu_ps(dq + r * cols + g * group + i, _mm256_mul_ps(n, vs));
      if (q) { __m256i z = _mm256_cvtps_epi32(n); int32_t u[8]; _mm256_storeu_si256((__m256i *)u, z); for (int j = 0; j < 8; j++) q[r * cols + g * group + i + j] = (int8_t)u[j]; }
    }
  }
}
// y[n][rows] = x[n][cols] * W^T, decoding (and optionally fake-quantizing) W one row at a time so nothing leaves L1/L2.
// mode 0 exact, else fit_sym(group, w, qmax, steps)
void expert_mul(int nv, const uint8_t *c, const uint8_t *sc, float factor, long rows, long cols, const float *x, long n, float *y,
                int mode, long group, const float *w, int qmax, int steps) {
  float a[4096] __attribute__((aligned(32))), d[4096] __attribute__((aligned(32))), s[4096]; long cb = nv ? cols / 2 : cols, sb = nv ? cols / 16 : cols / 32;
  for (long r = 0; r < rows; r++) {
    if (nv) nvfp4_decode(c + r * cb, sc + r * sb, factor, 1, cols, a); else mxfp8_decode(c + r * cb, sc + r * sb, 1, cols, a);
    const float *v = a; if (mode) { fit_sym(a, 1, cols, group, w, qmax, steps, 0, s, d); v = d; }
    for (long i = 0; i < n; i++) {
      const float *h = x + i * cols; __m256 p = _mm256_setzero_ps(), q = p, t = p, u = p;
      for (long j = 0; j < cols; j += 32) {
        p = _mm256_fmadd_ps(_mm256_loadu_ps(h + j), _mm256_load_ps(v + j), p); q = _mm256_fmadd_ps(_mm256_loadu_ps(h + j + 8), _mm256_load_ps(v + j + 8), q);
        t = _mm256_fmadd_ps(_mm256_loadu_ps(h + j + 16), _mm256_load_ps(v + j + 16), t); u = _mm256_fmadd_ps(_mm256_loadu_ps(h + j + 24), _mm256_load_ps(v + j + 24), u);
      }
      y[i * rows + r] = hsum(_mm256_add_ps(_mm256_add_ps(p, q), _mm256_add_ps(t, u)));
    }
  }
}
#include <immintrin.h>
// Fast symmetric fit of one row/group: 6 candidate steps around the optimum for the group's rms (16 levels: ~0.335 sigma; 256: ~max/127).
static float fit1(const float *p, long n, const float *w, int bits, int8_t *q) {
  float qm = bits == 4 ? 7 : 127; __m256 lo = _mm256_set1_ps(-qm - 1), hi = _mm256_set1_ps(qm), ss = _mm256_setzero_ps(), mx = ss, ab = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  for (long i = 0; i < n; i += 8) { __m256 v = _mm256_loadu_ps(p + i); ss = _mm256_fmadd_ps(v, v, ss); mx = _mm256_max_ps(mx, _mm256_and_ps(v, ab)); }
  float t[8], m = 0, rms = sqrtf(hsum(ss) / n); _mm256_storeu_ps(t, mx); for (int i = 0; i < 8; i++) if (t[i] > m) m = t[i];
  if (m == 0) { if (q) memset(q, 0, n); return 1e-6f; }
  static const float C4[6] = {.28f, .31f, .34f, .37f, .41f, .46f}, C8[6] = {1, .95f, .9f, .85f, .8f, .75f}; float best = -1, bs = m / qm;
  for (int k = 0; k < 6; k++) {
    float st = bits == 4 ? C4[k] * rms : C8[k] * m / qm; __m256 is = _mm256_set1_ps(1 / st), a = _mm256_setzero_ps(), b = a, a2 = a, b2 = a;
    for (long i = 0; i < n; i += 16) {
      __m256 v = _mm256_loadu_ps(p + i), v2 = _mm256_loadu_ps(p + i + 8);
      __m256 z = _mm256_max_ps(lo, _mm256_min_ps(hi, _mm256_round_ps(_mm256_mul_ps(v, is), 8))), z2 = _mm256_max_ps(lo, _mm256_min_ps(hi, _mm256_round_ps(_mm256_mul_ps(v2, is), 8)));
      __m256 y = w ? _mm256_mul_ps(z, _mm256_loadu_ps(w + i)) : z, y2 = w ? _mm256_mul_ps(z2, _mm256_loadu_ps(w + i + 8)) : z2;
      a = _mm256_fmadd_ps(y, v, a); b = _mm256_fmadd_ps(y, z, b); a2 = _mm256_fmadd_ps(y2, v2, a2); b2 = _mm256_fmadd_ps(y2, z2, b2);
    }
    float A = hsum(_mm256_add_ps(a, a2)), BB = hsum(_mm256_add_ps(b, b2)); if (BB > 0 && A * A / BB > best) { best = A * A / BB; bs = A / BB; }
  }
  if (q) { __m256 is = _mm256_set1_ps(1 / bs); for (long i = 0; i < n; i += 8) { int32_t u[8]; _mm256_storeu_si256((__m256i *)u, _mm256_cvtps_epi32(_mm256_max_ps(lo, _mm256_min_ps(hi, _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(p + i), is), 8))))); for (int j = 0; j < 8; j++) q[i + j] = (int8_t)u[j]; } }
  return bs;
}
// Convert one expert matrix; deint: checkpoint rows alternate gate/up -> store all gate rows, then all up rows.
void convert(int nv, const uint8_t *c, const uint8_t *sc, float factor, long rows, long cols, int deint, int bits, long group, const float *w, uint8_t *out, uint16_t *scale) {
  float a[4096] __attribute__((aligned(32))); int8_t q[4096]; long cb = nv ? cols / 2 : cols, sb = nv ? cols / 16 : cols / 32, G = cols / group;
  for (long r = 0; r < rows; r++) {
    if (nv) nvfp4_decode(c + r * cb, sc + r * sb, factor, 1, cols, a); else mxfp8_decode(c + r * cb, sc + r * sb, 1, cols, a);
    long o = deint ? (r & 1) * (rows / 2) + r / 2 : r;
    for (long g = 0; g < G; g++) scale[o * G + g] = _cvtss_sh(fit1(a + g * group, group, w ? w + g * group : 0, bits, q + g * group), 0);
    if (bits == 8) memcpy(out + o * cols, q, cols); else for (long i = 0; i < cols; i += 2) out[(o * cols + i) / 2] = (q[i] & 15) | (q[i + 1] << 4);
  }
}
// y[n][rows] = x * W^T for converted weights
void conv_mul(const uint8_t *c, const uint16_t *scale, int bits, long rows, long cols, long group, const float *x, long n, float *y) {
  float a[4096] __attribute__((aligned(32))); __m128i m = _mm_set1_epi8(15), eight = _mm_set1_epi8(8);
  for (long r = 0; r < rows; r++) {
    const uint8_t *p = c + r * cols * bits / 8;
    for (long i = 0; i < cols; i += 16) {
      __m128i b; if (bits == 8) b = _mm_loadu_si128((const __m128i *)(p + i));
      else { __m128i z = _mm_loadl_epi64((const __m128i *)(p + i / 2)); b = _mm_unpacklo_epi8(_mm_and_si128(z, m), _mm_and_si128(_mm_srli_epi16(z, 4), m)); b = _mm_sub_epi8(_mm_xor_si128(b, eight), eight); }
      __m256 s = _mm256_set1_ps(_cvtsh_ss(scale[r * (cols / group) + i / group]));
      _mm256_store_ps(a + i, _mm256_mul_ps(s, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)))); _mm256_store_ps(a + i + 8, _mm256_mul_ps(s, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b, 8)))));
    }
    for (long i = 0; i < n; i++) { const float *h = x + i * cols; __m256 p = _mm256_setzero_ps(), q = p, t = p, u = p;
      for (long j = 0; j < cols; j += 32) { p = _mm256_fmadd_ps(_mm256_loadu_ps(h + j), _mm256_load_ps(a + j), p); q = _mm256_fmadd_ps(_mm256_loadu_ps(h + j + 8), _mm256_load_ps(a + j + 8), q); t = _mm256_fmadd_ps(_mm256_loadu_ps(h + j + 16), _mm256_load_ps(a + j + 16), t); u = _mm256_fmadd_ps(_mm256_loadu_ps(h + j + 24), _mm256_load_ps(a + j + 24), u); }
      y[i * rows + r] = hsum(_mm256_add_ps(_mm256_add_ps(p, q), _mm256_add_ps(t, u))); }
  }
}
