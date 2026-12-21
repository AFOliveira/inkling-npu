// Host side of a layer visit: residual mixing, loop gates, norms, short convolutions and routing, in fp32. Everything with big matrices runs on the NPU.
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#define H 2304
typedef struct {
  int64_t nb, full, loop, bound;                                   // blocks in the bank before this visit
  const float *in_norm, *attn_q, *mlp_q, *mlp_norm, *msg_q, *attn_conv, *mlp_conv, *bias; const uint16_t *router, *down, *forget, *gain;
  float *h, *hn, *blk[4], *bank[2], *part, *a_st, *m_st, *out, *outn; // hn/blk/bank/outn are rms-normalised states, T x H
  uint16_t *xq, *xk, *xv, *ar, *x, *m;                              // fp16 NPU buffers
} Visit;
static inline float hs(__m256 v) { __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)); a = _mm_hadd_ps(a, a); return _mm_cvtss_f32(_mm_hadd_ps(a, a)); }
static float dot(const float *a, const float *b, long n) { __m256 s = _mm256_setzero_ps(), t = s; for (long i = 0; i < n; i += 16) { s = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s); t = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), t); } return hs(_mm256_add_ps(s, t)); }
static float dot16(const uint16_t *a, const float *b, long n) { __m256 s = _mm256_setzero_ps(), t = s; for (long i = 0; i < n; i += 16) { s = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((void *)(a + i))), _mm256_loadu_ps(b + i), s); t = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((void *)(a + i + 8))), _mm256_loadu_ps(b + i + 8), t); } return hs(_mm256_add_ps(s, t)); }
static void from16(const uint16_t *a, float *b, long n) { for (long i = 0; i < n; i += 8) _mm256_storeu_ps(b + i, _mm256_cvtph_ps(_mm_loadu_si128((void *)(a + i)))); }
static void to16(const float *a, uint16_t *b, long n) { for (long i = 0; i < n; i += 8) _mm_storeu_si128((void *)(b + i), _mm256_cvtps_ph(_mm256_loadu_ps(a + i), 0)); }
void normalize(const float *x, float *y) { float s = 1 / sqrtf(dot(x, x, H) / H + 1e-6f); for (int i = 0; i < H; i++) y[i] = x[i] * s; }
static void mix(const float **st, int n, const float *q, float *y) {
  float a[6], m = -1e30f, z = 0; for (int i = 0; i < n; i++) { a[i] = dot(st[i], q, H) / 48; if (a[i] > m) m = a[i]; }
  for (int i = 0; i < n; i++) z += a[i] = expf(a[i] - m);
  memset(y, 0, H * 4); for (int i = 0; i < n; i++) { float w = a[i] / z; for (int j = 0; j < H; j++) y[j] += w * st[i][j]; }
}
static void gate(const Visit *v, int i, float *h, const float *msg) {
  float c[2 * H], z[64], f[H], g[H]; normalize(h, c); normalize(msg, c + H);
  for (int r = 0; r < 64; r++) z[r] = dot16(v->down + (i * 64L + r) * 2 * H, c, 2 * H);
  for (int j = 0; j < H; j++) { f[j] = dot16(v->forget + (i * (long)H + j) * 64, z, 64); g[j] = dot16(v->gain + (i * (long)H + j) * 64, z, 64); }
  for (int j = 0; j < H; j++) h[j] = (1 - tanhf(f[j])) * h[j] + tanhf(g[j]) * msg[j];
}
static void conv(const uint16_t *raw, float *st, const float *tap, const float *add, int keep, float *out, int T, int n) {
  float w[4][H], *r[4] = {w[0], w[1], w[2], w[3]}; for (int k = 0; k < 3; k++) memcpy(r[k], st + k * H, H * 4);   // r[0..2] oldest..newest
  for (int t = 0; t < n; t++) {
    from16(raw + t * (long)H, r[3], H); float *o = out + t * (long)H; const float *a = add + t * (long)H;
    for (int j = 0; j < H; j++) o[j] = (r[3][j] * (1 + tap[j]) + r[2][j] * tap[H + j] + r[1][j] * tap[2 * H + j] + r[0][j] * tap[3 * H + j]) * 0.4472135955f + (keep ? a[j] : 0);
    float *x = r[0]; r[0] = r[1]; r[1] = r[2]; r[2] = r[3]; r[3] = x;
  }
  for (int k = 0; k < 3; k++) memcpy(st + k * H, r[k], H * 4);
}
static void normed(const float *x, const float *w, uint16_t *o) { float y[H]; normalize(x, y); for (int j = 0; j < H; j++) y[j] *= w[j]; to16(y, o, H); }
void pre_attn(const Visit *v, int t0, int t1) {
  for (long t = t0; t < t1; t++) {
    const float *st[6]; int n = 0; for (int i = 0; i < v->nb; i++) st[n++] = v->blk[i] + t * H; st[n++] = v->hn + t * H;
    float x[3][H], m[H]; int nq = v->full ? 3 : 1, no = v->full || v->loop ? 3 : 1; uint16_t *o[3] = {v->xq, v->xk, v->xv};
    for (int i = 0; i < nq; i++) mix(st, n, v->attn_q + i * H, x[i]); for (int i = nq; i < no; i++) memcpy(x[i], x[0], H * 4);
    for (int i = 0; i < no; i++) {
      if (v->loop) { const float *b[2] = {v->bank[0] + t * H, v->bank[1] + t * H}; mix(b, 2, v->msg_q + i * H, m); gate(v, i, x[i], m); }
      normed(x[i], v->in_norm + (v->full ? i * H : 0), o[i] + t * H);
    }
    if (no == 1) { memcpy(v->xk + t * H, v->xq + t * H, H * 2); memcpy(v->xv + t * H, v->xq + t * H, H * 2); }
  }
}
void attn_conv(const Visit *v, int T, int n) { conv(v->ar, v->a_st, v->attn_conv, v->h, !v->bound, v->part, T, n); }
void route(const Visit *v, int t0, int t1, int32_t *ids, float *ws) {
  for (long t = t0; t < t1; t++) {
    const float *st[6]; int n = 0; float pn[H], x[H], m[H], y[H]; for (int i = 0; i < v->nb; i++) st[n++] = v->blk[i] + t * H; if (v->bound) st[n++] = v->hn + t * H;
    normalize(v->part + t * H, pn); st[n++] = pn; mix(st, n, v->mlp_q, x);
    if (v->loop) { const float *b[2] = {v->bank[0] + t * H, v->bank[1] + t * H}; mix(b, 2, v->msg_q + 3 * H, m); gate(v, 3, x, m); }
    normalize(x, y); for (int j = 0; j < H; j++) y[j] *= v->mlp_norm[j]; to16(y, v->x + t * H, H);
    float p[128], s[128], z = 0; for (int e = 0; e < 128; e++) { p[e] = 1 / (1 + expf(-dot16(v->router + e * H, y, H))); s[e] = p[e] + v->bias[e]; }
    for (int k = 0; k < 8; k++) { int b = 0; for (int e = 1; e < 128; e++) if (s[e] > s[b]) b = e; ids[t * 8 + k] = b; z += ws[t * 8 + k] = p[b]; s[b] = -1e30f; }
    for (int k = 0; k < 8; k++) ws[t * 8 + k] *= 8 / z;
  }
}
void mlp_conv(const Visit *v, int T, int n) { conv(v->m, v->m_st, v->mlp_conv, v->part, 1, v->out, T, n); for (long t = 0; t < n; t++) normalize(v->out + t * H, v->outn + t * H); }
// ring-buffer writes for keys/values stored as [8, P, 128]; new rows are [T, 8, 128]
void kv_put(uint16_t *K, const uint16_t *k, long P, long pos, long n) { for (long t = 0; t < n; t++) for (long h = 0; h < 8; h++) memcpy(K + (h * P + (pos + t) % P) * 128, k + (t * 8 + h) * 128, 256); }

// distance-indexed bias for T queries at positions n..n+T-1 over [ring of P slots | T current tokens]; rp[r][1023 - d] is the reversed profile
void fill_bias(uint16_t *E, const uint16_t *rp, long n, long T, long P) {
  long N = P + T, lo = n > P ? n - P : 0; memset(E, 0, T * 16 * N * 2);
  for (long t = 0; t < T; t++) { long q = n + t, a = q - 1023 > lo ? q - 1023 : lo;                       // oldest position with a bias
    for (long r = 0; r < 16; r++) { uint16_t *e = E + (t * 16 + r) * N; const uint16_t *b = rp + r * 1024 + 1023 - q;   // b[p] = bias for a key at position p
      for (long p = a; p < n;) { long s = p % P, c = P - s < n - p ? P - s : n - p; memcpy(e + s, b + p, c * 2); p += c; }
      long p0 = q - 1023 > n ? q - 1023 : n; memcpy(e + P + p0 - n, b + p0, (q - p0 + 1) * 2); } }
}
void fill_mask(uint16_t *M, long n, long T, long P, long window, uint16_t neg) {
  long N = P + T; for (long t = 0; t < T; t++) { uint16_t *m = M + t * N; for (long j = 0; j < N; j++) m[j] = neg;
    long q = n + t, lo = q - window + 1 > n - P ? q - window + 1 : n - P; if (lo < 0) lo = 0; for (long p = lo; p < n; p++) m[p % P] = 0; for (long p = lo > n ? lo : n; p <= q; p++) m[P + p - n] = 0; }
}
// split-expert batches: rows of x listed in tok[] -> dst, and the weighted results back
void gather(const uint16_t *x, const int32_t *tok, long m, uint16_t *dst) { for (long i = 0; i < m; i++) memcpy(dst + i * H, x + tok[i] * (long)H, H * 2); }
void scatter(const uint16_t *y, const int32_t *tok, const float *w, long m, float *acc) { for (long i = 0; i < m; i++) { float *a = acc + tok[i] * (long)H; __m256 s = _mm256_set1_ps(w[i]); for (long j = 0; j < H; j += 8) _mm256_storeu_ps(a + j, _mm256_fmadd_ps(s, _mm256_cvtph_ps(_mm_loadu_si128((void *)(y + i * H + j))), _mm256_loadu_ps(a + j))); } }
void to_half(const float *a, uint16_t *b, long n) { to16(a, b, n); }
