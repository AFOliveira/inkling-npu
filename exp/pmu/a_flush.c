// for tests: takes over libgpu.so's calls of clFlush and lets only chosen ones through. gcc -O2 -shared -fPIC -o exp/pmu/out/liba_flush.so exp/pmu/a_flush.c -ldl
#define _GNU_SOURCE
#include <link.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
static int (*real)(void *); static void *lastq; static int n; static uint64_t mask = ~0ull; static void **slot, **slot2; static int kernels, at[16], nat, all; static int (*enq)(void *, void *, unsigned, const size_t *, const size_t *, const size_t *, unsigned, const void *, void *);
static int fake(void *q) { lastq = q; int i = n++; return i < 64 && !(mask >> i & 1) ? 0 : real(q); }
// free choice: send after the kernels numbered at[..] of a submission; the library's own calls are ignored
static int fake2(void *q, void *k, unsigned d, const size_t *o, const size_t *g, const size_t *l, unsigned m, const void *w, void *e) { int r = enq(q, k, d, o, g, l, m, w, e); lastq = q; kernels++; for (int i = 0; i < nat; i++) if (at[i] == kernels) real(q); return r; }
static int look(struct dl_phdr_info *d, size_t s, void *u) {
  if (!strstr(d->dlpi_name, "libgpu.so")) return 0; ElfW(Dyn) *y = 0; for (int i = 0; i < d->dlpi_phnum; i++) if (d->dlpi_phdr[i].p_type == PT_DYNAMIC) y = (void *)(d->dlpi_addr + d->dlpi_phdr[i].p_vaddr);
  ElfW(Sym) *sy = 0; const char *st = 0; ElfW(Rela) *r[2] = {0, 0}; size_t z[2] = {0, 0}; for (; y && y->d_tag; y++) { if (y->d_tag == DT_SYMTAB) sy = (void *)y->d_un.d_ptr; if (y->d_tag == DT_STRTAB) st = (void *)y->d_un.d_ptr; if (y->d_tag == DT_JMPREL) r[0] = (void *)y->d_un.d_ptr; if (y->d_tag == DT_PLTRELSZ) z[0] = y->d_un.d_val; if (y->d_tag == DT_RELA) r[1] = (void *)y->d_un.d_ptr; if (y->d_tag == DT_RELASZ) z[1] = y->d_un.d_val; }
  for (int k = 0; k < 2; k++) for (size_t i = 0; r[k] && i < z[k] / sizeof(ElfW(Rela)); i++) if (!strcmp(st + sy[ELF64_R_SYM(r[k][i].r_info)].st_name, "clFlush")) slot = (void **)(d->dlpi_addr + r[k][i].r_offset); else if (!strcmp(st + sy[ELF64_R_SYM(r[k][i].r_info)].st_name, "clEnqueueNDRangeKernel")) slot2 = (void **)(d->dlpi_addr + r[k][i].r_offset);
  return 0; }
static int set(void **slot, void *f) { uintptr_t p = (uintptr_t)slot & ~4095ul; if (mprotect((void *)p, 8192, PROT_READ | PROT_WRITE)) return -1; *slot = f; return 0; }
static int put(void *f) { return set(slot, f); }
int fl_on(void) { if (!slot) dl_iterate_phdr(look, 0); if (!slot) return -1; if (*slot != (void *)fake) { real = *slot; return put(fake); } return 0; }
void fl_points(const int *p, int k) { nat = k; for (int i = 0; i < k; i++) at[i] = p[i]; kernels = 0; mask = 0; n = 0; }
int fl_on2(void) { if (fl_on()) return -1; if (!slot2) return -2; if (*slot2 != (void *)fake2) { enq = *slot2; return set(slot2, fake2); } return 0; }
int fl_off(void) { if (slot2 && *slot2 == (void *)fake2) set(slot2, enq); return slot && *slot == (void *)fake ? put(real) : 0; }
void fl_mask(uint64_t m) { mask = m; } void fl_zero(void) { n = 0; } int fl_send(void) { int k = n; if (lastq) real(lastq); return k; }
