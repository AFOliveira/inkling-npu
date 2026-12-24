// how many 2 MB pages can be had? argv: GB, passes. Prints per pass how many came as large pages; frees everything at the end
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>
#define M2 (2ul << 20)
static long huge(void) { FILE *f = fopen("/proc/self/smaps_rollup", "r"); char l[256]; long k = 0; while (fgets(l, 256, f)) if (sscanf(l, "AnonHugePages: %ld", &k) == 1) break; fclose(f); return k >> 11; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int c, char **v) {
  size_t n = strtoull(v[1], 0, 10) << 30; int k = atoi(v[2]); char *p = mmap(0, n + M2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); p = (char *)(((size_t)p + M2 - 1) & ~(M2 - 1)); madvise(p, n, MADV_HUGEPAGE);
  for (int i = 0; i < k; i++) { double t = now(); for (size_t j = 0; j < n; j += M2) p[j] = 1; long h = huge(); printf("pass %d: %ld of %zu large pages, %.1f s\n", i, h, n / M2, now() - t); fflush(stdout);
    if (h * M2 >= n * .98) break; if (i + 1 < k) for (size_t j = 0; j < n; j += M2) { unsigned char r[512]; mincore(p + j, M2, r); int m = 0; for (int q = 0; q < 512; q++) m += r[q] & 1; if (m < 512) madvise(p + j, M2, MADV_DONTNEED); } }
}
