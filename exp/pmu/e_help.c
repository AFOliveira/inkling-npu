// CPU threads that do the arithmetic of a share of the experts' rows (INT4 x 8 bits, avx_vnni) while the GPU says so. Results are thrown away: this measures what the help could bring at most.
// gcc -O3 -march=native -shared -fPIC -o exp/pmu/out/libehelp.so exp/pmu/e_help.c -lpthread
#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <x86intrin.h>
static volatile int quit; static volatile uint32_t *flag; static int kn, toks; static struct { pthread_t t; int cpu; const uint8_t *p; size_t n, at; volatile uint64_t done, ns; char pad[64]; } K[16]; static volatile int sink;
// one piece: 4 rows x 9 blocks x 128 bytes; inputs biased to unsigned (the correction is a constant per row, so it costs nothing here)
__attribute__((noinline)) static int piece(const uint8_t *w, const uint8_t *x, int T) { __m256i m = _mm256_set1_epi8((char)0xF0), t = _mm256_setzero_si256();
  for (int r = 0; r < 4; r++) { __m256i a[8]; for (int j = 0; j < T; j++) a[j] = _mm256_setzero_si256();
    for (int c = 0; c < 9; c++) for (int k = 0; k < 4; k++) { __m256i v = _mm256_loadu_si256((const void *)(w + c * 512 + r * 128 + k * 32)), h = _mm256_and_si256(v, m), l = _mm256_and_si256(_mm256_slli_epi16(v, 4), m); for (int j = 0; j < T; j++) { const uint8_t *y = x + j * 2368 + c * 256 + k * 64; a[j] = _mm256_dpbusd_avx_epi32(a[j], _mm256_loadu_si256((const void *)y), l); a[j] = _mm256_dpbusd_avx_epi32(a[j], _mm256_loadu_si256((const void *)(y + 32)), h); } }
    for (int j = 0; j < T; j++) t = _mm256_add_epi32(t, a[j]); }
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1)); return _mm_cvtsi128_si32(_mm_hadd_epi32(s, s)); }
static void *go(void *a) { int i = (int)(intptr_t)a, z = 0; cpu_set_t c; CPU_ZERO(&c); CPU_SET(K[i].cpu, &c); pthread_setaffinity_np(pthread_self(), sizeof c, &c); uint8_t x[8 * 2368 + 64]; for (int j = 0; j < (int)sizeof x; j++) x[j] = j * 37;
  while (!quit) { if (!*flag) { _umonitor((void *)flag); if (!*flag) _umwait(1, __rdtsc() + 100000); continue; }      // at most about 35 us asleep
    for (int k = 0; k < 4; k++) { z += piece(K[i].p + K[i].at, x, toks); K[i].at += 4608; if (K[i].at + 4608 > K[i].n) K[i].at = 0; K[i].done += 4608; } }
  sink += z; return 0; }
void help_start(uint32_t *f, const int *cpus, int n, const uint8_t *p, size_t each, int T) { quit = 0; flag = f; kn = n; toks = T; for (int i = 0; i < n; i++) { K[i].cpu = cpus[i]; K[i].p = p + i * each; K[i].n = each; K[i].at = 0; K[i].done = 0; pthread_create(&K[i].t, 0, go, (void *)(intptr_t)i); } }
uint64_t help_bytes(void) { uint64_t s = 0; for (int i = 0; i < kn; i++) s += K[i].done; return s; }
void help_stop(void) { quit = 1; for (int i = 0; i < kn; i++) pthread_join(K[i].t, 0); kn = 0; }
