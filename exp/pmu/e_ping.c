// CPU side of e_ping.py: answers a counter written by a running GPU kernel. gcc -O3 -march=native -shared -fPIC -o exp/pmu/out/libeping.so exp/pmu/e_ping.c -lpthread
#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec * 1e-3; }
static struct { volatile int *a, *b; int n, cpu, how; double limit; int got; double first, last; } J; static pthread_t th;
// wait for a == i (written by the GPU), answer b = i; gives up after `limit` us in all
static void *pong(void *x) { cpu_set_t c; CPU_ZERO(&c); CPU_SET(J.cpu, &c); pthread_setaffinity_np(pthread_self(), sizeof c, &c); double t0 = now(); J.got = 0; J.first = J.last = 0;
  for (int i = 1; i <= J.n; i++) { int k = 0; while (*J.a < i) { if (J.how) _mm_clflushopt((void *)J.a), _mm_mfence(); else _mm_pause(); if (!(++k & 255) && now() - t0 > J.limit) return 0; } if (i == 1) J.first = now(); __atomic_store_n(J.b, i, __ATOMIC_SEQ_CST); J.got = i; } J.last = now(); return 0; }
void pong_start(int *a, int *b, int n, int cpu, int how, double limit) { J.a = a; J.b = b; J.n = n; J.cpu = cpu; J.how = how; J.limit = limit; pthread_create(&th, 0, pong, 0); }
int pong_stop(double *us) { pthread_join(th, 0); us[0] = J.first; us[1] = J.last; return J.got; }
// CPU threads claiming from a counter that GPU threads claim from as well
static struct { volatile int *c; int end, cpu, n; unsigned char *seen; double limit; } K[8]; static pthread_t kt[8]; static int kn;
static void *claimer(void *x) { int i = (int)(intptr_t)x; cpu_set_t c; CPU_ZERO(&c); CPU_SET(K[i].cpu, &c); pthread_setaffinity_np(pthread_self(), sizeof c, &c); double t0 = now(); while (*K[i].c < 1) { _mm_pause(); if (now() - t0 > K[i].limit) return 0; }
  for (;;) { int v = __atomic_fetch_add(K[i].c, 1, __ATOMIC_SEQ_CST); if (v >= K[i].end) return 0; K[i].seen[v]++; K[i].n++; double t = now(); while (now() - t < .4) _mm_pause(); if (now() - t0 > K[i].limit) return 0; } }
void claim_start(int *c, int end, const int *cpus, int n, unsigned char *seen, double limit) { kn = n; for (int i = 0; i < n; i++) { K[i].c = c; K[i].end = end; K[i].cpu = cpus[i]; K[i].n = 0; K[i].seen = seen + (long)i * end; K[i].limit = limit; pthread_create(kt + i, 0, claimer, (void *)(intptr_t)i); } }
int claim_stop(void) { int s = 0; for (int i = 0; i < kn; i++) { pthread_join(kt[i], 0); s += K[i].n; } return s; }
// one direction at a time. watch: when does *a become 1? tell: writes *b = 1 after `wait` us. Times on the CPU's clock
static double seen_at; static void *watch(void *x) { double t0 = now(); seen_at = 0; while (now() - t0 < J.limit) if (*J.a) { seen_at = now(); return 0; } return 0; }
static void *tell(void *x) { double t0 = now(); while (now() - t0 < J.limit) _mm_pause(); *J.b = 1; _mm_clflush((void *)J.b); _mm_mfence(); seen_at = now(); return 0; }
void one_start(int *a, int *b, int which, double us) { J.a = a; J.b = b; J.limit = us; pthread_create(&th, 0, which ? tell : watch, 0); }
double one_stop(void) { pthread_join(th, 0); return seen_at; }
double one_now(void) { return now(); }
