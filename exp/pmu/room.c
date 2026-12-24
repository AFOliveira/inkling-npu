// asks for N GB in 2 MB pages and gives them back: the kernel clears caches and joins free memory on the way, so that the next big allocation gets large pages
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
int main(int c, char **v) { size_t n = strtoull(v[1], 0, 10) << 30; char *p = mmap(0, n + (2 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); if (p == MAP_FAILED) return 1; p = (char *)(((size_t)p + (2 << 20) - 1) & ~((2ul << 20) - 1)); madvise(p, n, MADV_HUGEPAGE); for (size_t i = 0; i < n; i += 2 << 20) p[i] = 1; return 0; }
