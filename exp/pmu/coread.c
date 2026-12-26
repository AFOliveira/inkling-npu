// CPU threads that read memory in a loop until told to stop; bytes read per thread. gcc -O3 -march=native -shared -fPIC -o exp/pmu/out/libcoread.so exp/pmu/coread.c -lpthread
#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <string.h>
static volatile int stop; static struct { pthread_t t; int cpu; const char *p; size_t n; volatile uint64_t done; char pad[64]; } w[32]; static int k; static volatile uint64_t sink;
static void *go(void *a) { int i = (int)(intptr_t)a; cpu_set_t c; CPU_ZERO(&c); CPU_SET(w[i].cpu, &c); pthread_setaffinity_np(pthread_self(), sizeof c, &c); __m256i s = _mm256_setzero_si256();
  while (!stop) for (size_t o = 0; o < w[i].n && !stop; o += 1 << 20) { for (size_t j = 0; j < 1 << 20; j += 128) { const __m256i *v = (const __m256i *)(w[i].p + o + j); s = _mm256_xor_si256(s, _mm256_xor_si256(_mm256_xor_si256(_mm256_loadu_si256(v), _mm256_loadu_si256(v + 1)), _mm256_xor_si256(_mm256_loadu_si256(v + 2), _mm256_loadu_si256(v + 3)))); } w[i].done += 1 << 20; }
  sink ^= _mm256_extract_epi64(s, 0); return 0; }
void co_start(const int *cpus, int n, const char *p, size_t each) { stop = 0; k = n; for (int i = 0; i < n; i++) { w[i].cpu = cpus[i]; w[i].p = p + i * each; w[i].n = each; w[i].done = 0; pthread_create(&w[i].t, 0, go, (void *)(intptr_t)i); } }
uint64_t co_bytes(void) { uint64_t s = 0; for (int i = 0; i < k; i++) s += w[i].done; return s; }
void co_stop(void) { stop = 1; for (int i = 0; i < k; i++) pthread_join(w[i].t, 0); }
