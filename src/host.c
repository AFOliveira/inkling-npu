// Host side of a layer visit: residual mixing, loop gates, norms, short convolutions and routing, in fp32. Everything with big matrices runs on the NPU.
// At the end: weights repacked for the GPU.
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <pthread.h>
#include <sched.h>
#include <semaphore.h>
#define H 2304
typedef struct {
  int64_t nb, full, loop, bound;                                   // blocks in the bank before this visit
  const float *in_norm, *attn_q, *mlp_q, *mlp_norm, *msg_q, *attn_conv, *mlp_conv, *bias; const uint16_t *router, *down, *forget, *gain;
  float *h, *hn, *blk[4], *bank[2], *part, *a_st, *m_st, *out, *outn; // hn/blk/bank/outn are rms-normalised states, T x H
  uint16_t *xq, *xk, *xv, *ar, *x, *m;                              // fp16 NPU buffers
  const uint16_t *fg;                                               // forget and gain weights repacked: [4 gates][2][H/16][64][16]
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

// ---- up to 8 tokens at once, one thread. Every weight matrix is read once for all tokens, and the part of a gate that only depends on the previous
// pass (its message) is computed by prep() while the NPU is busy. Same results as pre_attn/route up to rounding
// Y [n, rows] += X [n, cols] W'; W has `stride` values per row; cols a multiple of 16
static void mul16(const uint16_t *W, long rows, long cols, long stride, const float *X, int n, float *Y, long ystep) {
  for (long r = 0; r < rows; r++) { const uint16_t *w = W + r * stride; int t = 0;
    for (; t + 4 <= n; t += 4) { const float *x0 = X + t * cols, *x1 = x0 + cols, *x2 = x1 + cols, *x3 = x2 + cols; __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
      for (long i = 0; i < cols; i += 16) { __m256 u = _mm256_cvtph_ps(_mm_loadu_si128((void *)(w + i))), v = _mm256_cvtph_ps(_mm_loadu_si128((void *)(w + i + 8)));
        a0 = _mm256_fmadd_ps(u, _mm256_loadu_ps(x0 + i), a0); b0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x0 + i + 8), b0); a1 = _mm256_fmadd_ps(u, _mm256_loadu_ps(x1 + i), a1); b1 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x1 + i + 8), b1);
        a2 = _mm256_fmadd_ps(u, _mm256_loadu_ps(x2 + i), a2); b2 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x2 + i + 8), b2); a3 = _mm256_fmadd_ps(u, _mm256_loadu_ps(x3 + i), a3); b3 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x3 + i + 8), b3); }
      float *y = Y + t * ystep + r; y[0] += hs(_mm256_add_ps(a0, b0)); y[ystep] += hs(_mm256_add_ps(a1, b1)); y[2 * ystep] += hs(_mm256_add_ps(a2, b2)); y[3 * ystep] += hs(_mm256_add_ps(a3, b3)); }
    for (; t < n; t++) Y[t * ystep + r] += dot16(w, X + t * cols, cols); }
}
// Y [n, H] = Z [n, 64] times a repacked [H/16][64][16] matrix
static void up64(const uint16_t *W, float (*Z)[64], int n, float (*Y)[H]) {
  for (int t = 0; t < n; t += 4) for (long c = 0; c < H; c += 16) { const uint16_t *w = W + c * 64; int m = n - t < 4 ? n - t : 4; __m256 a[4], b[4]; for (int j = 0; j < 4; j++) a[j] = b[j] = _mm256_setzero_ps();
#define ROW(j) { __m256 z = _mm256_broadcast_ss(&Z[t + j][r]); a[j] = _mm256_fmadd_ps(z, u, a[j]); b[j] = _mm256_fmadd_ps(z, v, b[j]); }
#define ALL(body) for (int r = 0; r < 64; r++) { __m256 u = _mm256_cvtph_ps(_mm_load_si128((void *)(w + r * 16))), v = _mm256_cvtph_ps(_mm_load_si128((void *)(w + r * 16 + 8))); body }
    if (m == 4) ALL(ROW(0) ROW(1) ROW(2) ROW(3)) else if (m == 3) ALL(ROW(0) ROW(1) ROW(2)) else if (m == 2) ALL(ROW(0) ROW(1)) else ALL(ROW(0))
    for (int j = 0; j < m; j++) { _mm256_storeu_ps(Y[t + j] + c, a[j]); _mm256_storeu_ps(Y[t + j] + c + 8, b[j]); } }
}
static float PM[4][8][H], PZ[4][8][64]; static const Visit *PV[4];                          // prepared messages, their half of the projection, and for which visit
void prep_wait(void);
void prep_reset(void) { prep_wait(); PV[0] = PV[1] = PV[2] = PV[3] = 0; }
static void fetch(const void *p, long n) { for (long i = 0; i < n; i += 64) _mm_prefetch((const char *)p + i, _MM_HINT_T1); }
void prep(const Visit *v, int i0, int i1, int n) {                                          // gates i0..i1-1 of a coming visit
  if (i1 == 4) fetch(v->router, 128L * H * 2); if (!v->loop) return;
  for (int i = i0; i < i1; i++) { float c[8][H]; const uint16_t *d = v->down + i * 64L * 2 * H;
    for (long t = 0; t < n; t++) { const float *b[2] = {v->bank[0] + t * H, v->bank[1] + t * H}; mix(b, 2, v->msg_q + i * H, PM[i][t]); normalize(PM[i][t], c[t]); }
    memset(PZ[i], 0, sizeof PZ[i]); mul16(d + H, 64, H, 2 * H, c[0], n, PZ[i][0], 64); for (int r = 0; r < 64; r++) fetch(d + r * 2L * H, H * 2); fetch(v->fg + i * 2L * H * 64, 2L * H * 64 * 2); PV[i] = v; }
}
// prep() on a helper thread, so that the caller can block in the NPU call meanwhile (OpenVINO's own asynchronous calls cost 0.2 ms more each)
static struct { const Visit *v; int i0, i1, n; } job; static sem_t go; static volatile int pending, started;
static void *helper(void *_) { for (;;) { while (sem_wait(&go)); prep(job.v, job.i0, job.i1, job.n); __atomic_store_n(&pending, 0, __ATOMIC_RELEASE); } return _; }
void prep_wait(void) { for (int i = 0; __atomic_load_n(&pending, __ATOMIC_ACQUIRE); i++) if (i < 2000) _mm_pause(); else sched_yield(); }
void prep_start(const Visit *v, int i0, int i1, int n) {
  if (!started) { pthread_t t; sem_init(&go, 0, 0); pthread_create(&t, 0, helper, 0); pthread_detach(t); started = 1; }
  prep_wait(); job.v = v; job.i0 = i0; job.i1 = i1; job.n = n; __atomic_store_n(&pending, 1, __ATOMIC_RELEASE); sem_post(&go);
}
static void gates(const Visit *v, int i, float (*h)[H], int n, int t0) {                    // gate() for tokens t0..t0+n-1
  float c[8][H], z[8][64], f[8][H], g[8][H]; if (PV[i] != v) prep(v, i, i + 1, t0 + n);
  for (int t = 0; t < n; t++) { normalize(h[t], c[t]); memcpy(z[t], PZ[i][t0 + t], 256); } mul16(v->down + i * 64L * 2 * H, 64, H, 2 * H, c[0], n, z[0], 64);
  const uint16_t *w = v->fg + i * 2L * H * 64; up64(w, z, n, f); up64(w + H * 64L, z, n, g);
  for (int t = 0; t < n; t++) { const float *m = PM[i][t0 + t]; for (int j = 0; j < H; j++) h[t][j] = (1 - tanhf(f[t][j])) * h[t][j] + tanhf(g[t][j]) * m[j]; } PV[i] = 0;
}
void pre_attn_few(const Visit *v, int n) {
  prep_wait();
  if (n > 8) { _Pragma("omp parallel for schedule(static) num_threads(4)") for (int t = 0; t < n; t++) pre_attn(v, t, t + 1); return; } if (!v->loop) { pre_attn(v, 0, n); return; }
  uint16_t *o[3] = {v->xq, v->xk, v->xv}; float x0[8][H], x[8][H];
  for (int i = 0; i < 3; i++) {
    if (!i || v->full) for (long t = 0; t < n; t++) { const float *st[6]; int k = 0; for (int j = 0; j < v->nb; j++) st[k++] = v->blk[j] + t * H; st[k++] = v->hn + t * H; mix(st, k, v->attn_q + (v->full ? i * H : 0), x0[t]); }
    memcpy(x, x0, n * sizeof x[0]); gates(v, i, x, n, 0); for (long t = 0; t < n; t++) normed(x[t], v->in_norm + (v->full ? i * H : 0), o[i] + t * H); }
}
void route_few(const Visit *v, int n, int32_t *ids, float *ws) {
  prep_wait();
  if (n > 8) { _Pragma("omp parallel for schedule(static) num_threads(4)") for (int t = 0; t < n; t++) route(v, t, t + 1, ids, ws); return; }
  float x[8][H], y[8][H], pr[8][128];
  for (long t = 0; t < n; t++) { const float *st[6]; int c = 0; float pn[H]; for (int i = 0; i < v->nb; i++) st[c++] = v->blk[i] + t * H; if (v->bound) st[c++] = v->hn + t * H; normalize(v->part + t * H, pn); st[c++] = pn; mix(st, c, v->mlp_q, x[t]); }
  if (v->loop) gates(v, 3, x, n, 0);
  for (long t = 0; t < n; t++) { normalize(x[t], y[t]); for (int j = 0; j < H; j++) y[t][j] *= v->mlp_norm[j]; to16(y[t], v->x + t * H, H); }
  memset(pr, 0, sizeof pr); mul16(v->router, 128, H, H, y[0], n, pr[0], 128);
  for (long t = 0; t < n; t++) { float s[128], z = 0, *w = ws + t * 8; int32_t *id = ids + t * 8; for (int e = 0; e < 128; e++) { pr[t][e] = 1 / (1 + expf(-pr[t][e])); s[e] = pr[t][e] + v->bias[e]; }
    for (int j = 0; j < 8; j++) { int b = 0; for (int e = 1; e < 128; e++) if (s[e] > s[b]) b = e; id[j] = b; z += w[j] = pr[t][b]; s[b] = -1e30f; } for (int j = 0; j < 8; j++) w[j] *= 8 / z; }
}
// distinct experts of n tokens (ascending) -> ex; g [slots][T] gets each expert's routing weight per token, zero elsewhere. Returns their number
int plan(const int32_t *ids, const float *ws, int n, int32_t *ex, float *g) {
  int at[128], u = 0; for (int e = 0; e < 128; e++) at[e] = -1; for (int i = 0; i < n * 8; i++) at[ids[i]] = 0; for (int e = 0; e < 128; e++) if (!at[e]) { ex[u] = e; at[e] = u++; }
  memset(g, 0, u * 8 * 4); for (int i = 0; i < n * 8; i++) g[at[ids[i]] * 8 + i / 8] = ws[i]; return u;
}
void put_gates(const float *g, int k, int K, int T, uint16_t *dst) { for (int i = 0; i < K; i++) for (int t = 0; t < T; t++) dst[i * T + t] = i < k ? _cvtss_sh(g[i * 8 + t], 0) : 0; }
void sum16(uint16_t *y, const uint16_t *x, long n) { for (long i = 0; i < n; i += 8) _mm_storeu_si128((void *)(y + i), _mm256_cvtps_ph(_mm256_add_ps(_mm256_cvtph_ps(_mm_loadu_si128((void *)(y + i))), _mm256_cvtph_ps(_mm_loadu_si128((void *)(x + i)))), 0)); }
// scale factors of the chosen experts into the fixed buffer of a request: [k, 2, H]
void put_scales(const uint16_t *all, const int32_t *ex, int k, uint16_t *dst) { for (int i = 0; i < k; i++) if (ex[i] >= 0) memcpy(dst + i * 2L * H, all + ex[i] * 2L * H, H * 4); }
// ---- draft head and sampling
// k largest of x[0..n), sorted; x is fp16 or fp32
static void top(const uint16_t *h, const float *f, long n, long off, int k, int32_t *id, float *val) {
  int m = 0; float thr = -1e30f; for (long i = 0; i < n; i += 8) {
    float t[8]; __m256 v; if (i + 8 <= n) v = h ? _mm256_cvtph_ps(_mm_loadu_si128((void *)(h + i))) : _mm256_loadu_ps(f + i);
    else { float u[8]; for (int j = 0; j < 8; j++) u[j] = i + j < n ? (h ? _cvtsh_ss(h[i + j]) : f[i + j]) : -1e30f; v = _mm256_loadu_ps(u); }
    int hit = _mm256_movemask_ps(_mm256_cmp_ps(v, _mm256_set1_ps(thr), _CMP_GT_OQ)); if (!hit) continue; _mm256_storeu_ps(t, v);
    for (; hit; hit &= hit - 1) { int j = __builtin_ctz(hit); if (m == k && t[j] <= val[k - 1]) continue; int p = m < k ? m++ : k - 1; for (; p > 0 && val[p - 1] < t[j]; p--) { val[p] = val[p - 1]; id[p] = id[p - 1]; } val[p] = t[j]; id[p] = off + i + j; }
    if (m == k) thr = val[k - 1]; }
}
void top16(const uint16_t *x, long n, int k, int32_t *id, float *val) { top(x, 0, n, 0, k, id, val); }
// one step of the recurrent head: base logits + INT8 table x latent (256), then the k best
void draft_step(const uint16_t *base, const int8_t *W, const float *s, const float *b, const int32_t *sum, const float *latent, long nv, int k, int32_t *id, float *val) {
  uint8_t u[256] __attribute__((aligned(32))); for (int i = 0; i < 256; i++) u[i] = (uint8_t)(int)(lrintf(latent[i] * 127) + 128);   // latent is a tanh
  enum { P = 4 }; int32_t ids[P][64]; float vals[P][64]; long c = (nv / P + 7) & ~7L;
  _Pragma("omp parallel for schedule(static, 1) num_threads(P)") for (int p = 0; p < P; p++) {
    long lo = p * c, hi = p == P - 1 ? nv : lo + c; float *col = aligned_alloc(32, ((hi - lo + 15) & ~7L) * 4);
    for (long r = lo; r < hi; r++) { __m256i a = _mm256_setzero_si256(), d = a; const int8_t *w = W + r * 256;
      for (int i = 0; i < 256; i += 64) { a = _mm256_dpbusd_avx_epi32(a, _mm256_load_si256((void *)(u + i)), _mm256_loadu_si256((void *)(w + i))); d = _mm256_dpbusd_avx_epi32(d, _mm256_load_si256((void *)(u + i + 32)), _mm256_loadu_si256((void *)(w + i + 32))); }
      a = _mm256_add_epi32(a, d); __m128i q = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1)); q = _mm_hadd_epi32(q, q); q = _mm_hadd_epi32(q, q);
      col[r - lo] = _cvtsh_ss(base[r]) + b[r] + (_mm_cvtsi128_si32(q) - 128 * sum[r]) * s[r] / 127; }
    top(0, col, hi - lo, lo, k, ids[p], vals[p]); free(col); }
  int at[P] = {0}; for (int i = 0; i < k; i++) { int m = -1; for (int p = 0; p < P; p++) if (at[p] < k && (m < 0 || vals[p][at[p]] > vals[m][at[m]])) m = p; id[i] = ids[m][at[m]]; val[i] = vals[m][at[m]++]; }
}
// The recurrent head only has to look at tokens that are likely already: for each of `np` positions the ~k best of base + bias, unordered (k + k/2 at most; a sample
// of every 16th token sets the limit). Returns their number in cnt
void likely(const uint16_t *base, long step, const float *b, long nv, int np, int k, int32_t *id, int32_t *cnt) {
  _Pragma("omp parallel for schedule(dynamic, 1) num_threads(4)") for (int p = 0; p < np; p++) {
    const uint16_t *y = base + p * step; float s[1 << 14], v[1024]; int32_t x[1024], m = 0, cap = k + k / 2, *o = id + (long)p * cap, q = k / 16; for (long i = 0; i * 16 < nv; i++) s[i] = _cvtsh_ss(y[i * 16]) + b[i * 16]; top(0, s, (nv + 15) / 16, 0, q, x, v);
    __m256 thr = _mm256_set1_ps(v[q - 1]); for (long i = 0; i + 8 <= nv && m <= cap - 8; i += 8) for (int h = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_add_ps(_mm256_cvtph_ps(_mm_loadu_si128((void *)(y + i))), _mm256_loadu_ps(b + i)), thr, _CMP_GE_OQ)); h; h &= h - 1) o[m++] = i + __builtin_ctz(h);
    cnt[p] = m; }
}
// draft_step for those tokens only
void draft_likely(const uint16_t *base, const int8_t *W, const float *s, const float *b, const int32_t *sum, const float *latent, const int32_t *c, int m, int k, int32_t *id, float *val) {
  uint8_t u[256] __attribute__((aligned(32))); float col[1 << 15]; int32_t at[64]; for (int i = 0; i < 256; i++) u[i] = (uint8_t)(int)(lrintf(latent[i] * 127) + 128);
  for (int j = 0; j < m; j++) { long r = c[j]; const int8_t *w = W + r * 256; if (j + 12 < m) for (int i = 0; i < 256; i += 64) _mm_prefetch((const char *)W + c[j + 12] * 256L + i, _MM_HINT_T0); __m256i a = _mm256_setzero_si256();
    for (int i = 0; i < 256; i += 32) a = _mm256_dpbusd_avx_epi32(a, _mm256_load_si256((void *)(u + i)), _mm256_loadu_si256((void *)(w + i)));
    __m128i q = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1)); q = _mm_hadd_epi32(q, q); q = _mm_hadd_epi32(q, q); col[j] = _cvtsh_ss(base[r]) + b[r] + (_mm_cvtsi128_si32(q) - 128 * sum[r]) * s[r] / 127; }
  while (m & 7) col[m++] = -1e30f; top(0, col, m, 0, k, at, val); for (int i = 0; i < k; i++) id[i] = c[at[i]];
}
// ---- weights in the order in which the GPU kernels read them
// n experts of 3,981,312 bytes: gate rows, up rows (1,152 bytes each), down rows (576). Pieces of 4,608 bytes, one per claim of a thread: 2 gate + 2 up rows,
// 128 bytes of each in turn; then 8 down rows, 64 bytes of each in turn
void pack_experts(const uint8_t *e, uint8_t *o, long n) {
  for (long x = 0; x < n; x++, e += 3981312) {
    for (int r = 0; r < 1152; r += 2) for (int c = 0; c < 9; c++) for (int i = 0; i < 4; i++, o += 128) memcpy(o, e + (r + (i & 1) + (i >> 1) * 1152L) * 1152 + c * 128, 128);
    for (int r = 0; r < H; r += 8) for (int c = 0; c < 9; c++) for (int i = 0; i < 8; i++, o += 64) memcpy(o, e + 2654208 + (r + i) * 576L + c * 64, 64); }
}
// INT4 rows for the GPU, by fours: a block of 256 columns (128 bytes) of each of the 4 rows in turn, then 4 x cols / 48 fp16 scales. The kernels read a block as 16-bit
// words; word k * 16 + l holds columns (j * 4 + k) * 16 + l in its nibbles j = 0..3. A scale belongs to lane l of the 16 GPU lanes over 3 blocks.
// lanes: for the kernels with integer dot products, 32-bit words instead, so that the 8 columns of a word share a scale: word k * 16 + l holds in byte j the columns
// (k * 4 + j) * 16 + l (low nibble) and 128 more (high)
// x: one row's nibbles (-8..7), s: its scales, each to be multiplied with sc
static void int4_put(const int8_t *x, const float *s, float sc, long r, long cols, int lanes, uint8_t *out) {
  uint8_t *p = out + r / 4 * (2 * cols + 4 * cols / 48 * 2), *o = p + (r & 3) * 128; uint16_t *z = (uint16_t *)(p + 2 * cols) + (r & 3) * cols / 48;
  for (long g = 0; g < cols / 48; g++) z[g] = _cvtss_sh(s[g] * sc, 0);
  for (long b = 0; b < cols / 256; b++, x += 256, o += 512) if (lanes) for (int q = 0; q < 8; q++) for (int l = 0; l < 16; l++) o[q / 4 * 64 + l * 4 + q % 4] = (x[q * 16 + l] & 15) | (x[128 + q * 16 + l] & 15) << 4;
    else for (int c = 0; c < 64; c++) { o[2 * c] = (x[c] & 15) | (x[c + 64] & 15) << 4; o[2 * c + 1] = (x[c + 128] & 15) | (x[c + 192] & 15) << 4; }
}
// nibbles q [rows][cols] with their scales s [rows][cols / 48] and a scale sc per row, in that order
void int4_pack(const int8_t *q, const float *s, const float *sc, long rows, long cols, int lanes, uint8_t *out) {
  _Pragma("omp parallel for num_threads(12)") for (long r = 0; r < rows; r++) int4_put(q + r * cols, s + r * (cols / 48), sc[r], r, cols, lanes, out);
}
// INT8 rows -> the same by plain rounding, with the best of 12 scales by squared error
void int4_rows(const int8_t *w, const float *sc, long rows, long cols, int lanes, uint8_t *out) {
#pragma omp parallel for num_threads(12)
  for (long r = 0; r < rows; r++) { const int8_t *x = w + r * cols; int8_t y[3072]; float s[64];
    for (int m = 0; m < cols / 768; m++) for (int l = 0; l < 16; l++) { int c[48], n = 0, top = 1; for (int b = 0; b < 3; b++) for (int h = 0; h < 2; h++) for (int k = 0; k < 8; k++) c[n++] = (m * 3 + b) * 256 + h * 128 + k * 16 + l;
      for (int i = 0; i < 48; i++) { int a = abs(x[c[i]]); if (a > top) top = a; }
      float best = 1e30f, z = 1; for (int k = 0; k < 12; k++) { float t = top / 7.5f * (1 - .05f * k), q = 1 / t, e = 0; for (int i = 0; i < 48; i++) { float v = rintf(x[c[i]] * q); v = v < -8 ? -8 : v > 7 ? 7 : v; float d = v * t - x[c[i]]; e += d * d; } if (e < best) { best = e; z = t; } }
      s[m * 16 + l] = z; for (int i = 0; i < 48; i++) { float v = rintf(x[c[i]] / z); y[c[i]] = v < -8 ? -8 : v > 7 ? 7 : (int)v; } }
    int4_put(y, s, sc[r], r, cols, lanes, out); }
}

// the draft's INT4 rows (columns in order, low nibble first) -> pairs of rows for d_rows: 128 bytes of one (columns 0-127 low, 128-255 high), 128 of the other
void draft_rows(const uint8_t *w, long rows, long cols, uint8_t *o) {
  _Pragma("omp parallel for num_threads(8)") for (long r = 0; r < rows; r++) { const uint8_t *x = w + r * cols / 2; uint8_t *y = o + (r & ~1L) * cols / 2 + (r & 1) * 128;
    for (long c = 0; c < cols; c += 256) for (int i = 0; i < 128; i++) { long a = c + i, b = a + 128; int lo = x[a / 2] >> (a & 1) * 4 & 15, hi = x[b / 2] >> (b & 1) * 4 & 15; y[c + i] = lo | hi << 4; } }
}
