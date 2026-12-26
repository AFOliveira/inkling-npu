// Thin OpenCL layer: shared memory, a list of kernel calls recorded once, and running that list for a batch of T tokens.
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <sys/prctl.h>
typedef void *(*alloc_fn)(cl_context, const intptr_t *, size_t, cl_uint, cl_int *); typedef void *(*alloc_dev_fn)(cl_context, cl_device_id, const intptr_t *, size_t, cl_uint, cl_int *); typedef cl_int (*setptr_fn)(cl_kernel, cl_uint, const void *);
static cl_platform_id pf; static cl_device_id dev; static cl_context ctx; static cl_command_queue q, qp; static cl_program prog; static alloc_fn host_alloc; static alloc_dev_fn dev_alloc; static setptr_fn setptr;
typedef struct { cl_kernel k; size_t gx, gy, lx; int name, alone, per, lo, hi, off, from, to; } Cmd; static Cmd *cmds; static int nc, cap; static char names[256][32], msg[65536]; static int nn; static double ms[256]; static cl_event *ev; static cl_ulong *span;
const char *g_msg(void) { return msg; }
static int fail(const char *w, cl_int e) { snprintf(msg, sizeof msg, "%s: OpenCL error %d", w, e); return -1; }
int g_program(const char *src, const char *opts, const char *cache);
int g_init(const char *src, const char *opts, const char *cache) {
  cl_platform_id p[8]; cl_uint n = 0; cl_int e; if (clGetPlatformIDs(8, p, &n) || !n) return fail("no OpenCL driver", 0);
  for (cl_uint i = 0; i < n && !dev; i++) if (!clGetDeviceIDs(p[i], CL_DEVICE_TYPE_GPU, 1, &dev, 0)) pf = p[i]; else dev = 0;
  if (!dev) return fail("no GPU", 0);
  ctx = clCreateContext(0, 1, &dev, 0, 0, &e); if (e) return fail("context", e);
  // out of order with explicit barriers: a dependent kernel costs 4 us that way, 35 us in an in-order queue. Low priority: the desktop goes first
  cl_queue_properties lo[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, CL_QUEUE_PRIORITY_KHR, CL_QUEUE_PRIORITY_LOW_KHR, 0}, pr[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE | CL_QUEUE_PROFILING_ENABLE, CL_QUEUE_PRIORITY_KHR, CL_QUEUE_PRIORITY_LOW_KHR, 0};
  q = clCreateCommandQueueWithProperties(ctx, dev, lo, &e); if (e) return fail("queue", e); qp = clCreateCommandQueueWithProperties(ctx, dev, pr, &e); if (e) return fail("queue", e);
  host_alloc = (alloc_fn)clGetExtensionFunctionAddressForPlatform(pf, "clHostMemAllocINTEL"); dev_alloc = (alloc_dev_fn)clGetExtensionFunctionAddressForPlatform(pf, "clDeviceMemAllocINTEL"); setptr = (setptr_fn)clGetExtensionFunctionAddressForPlatform(pf, "clSetKernelArgMemPointerINTEL"); if (!host_alloc || !dev_alloc || !setptr) return fail("no shared memory support", 0);
  int r = g_program(src, opts, cache); return r < 0 ? r : 0;
}
static int build(const char *src, const char *opts, const char *cache) {
  cl_int e; prog = 0;
  FILE *f = fopen(cache, "rb"); if (f) { fseek(f, 0, SEEK_END); size_t sz = ftell(f); rewind(f); unsigned char *b = malloc(sz); const unsigned char *cb = b; if (fread(b, 1, sz, f) == sz) { prog = clCreateProgramWithBinary(ctx, 1, &dev, &sz, &cb, 0, &e); if (e || clBuildProgram(prog, 1, &dev, opts, 0, 0)) prog = 0; } fclose(f); free(b); if (prog) return 0; }
  prog = clCreateProgramWithSource(ctx, 1, &src, 0, &e); if (e) return fail("program", e);
  e = clBuildProgram(prog, 1, &dev, opts, 0, 0); clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof msg, msg, 0); if (e) return -2;
  size_t sz; clGetProgramInfo(prog, CL_PROGRAM_BINARY_SIZES, sizeof sz, &sz, 0); unsigned char *b = malloc(sz); clGetProgramInfo(prog, CL_PROGRAM_BINARIES, sizeof b, &b, 0); if ((f = fopen(cache, "wb"))) { fwrite(b, 1, sz, f); fclose(f); } free(b); return 0;
}
// compiles the kernels g_add() uses from now on and returns their number, with which g_use() can go back to them; `cache` keeps the compiled form
static cl_program progs[256]; static int np;
int g_program(const char *src, const char *opts, const char *cache) { int e = build(src, opts, cache); if (e) return e; if (np == 256) return fail("too many programs", 0); progs[np] = prog; return np++; }
void g_use(int i) { prog = progs[i]; }
void g_free(void *p) { static cl_int (*f)(cl_context, void *); if (!f) f = clGetExtensionFunctionAddressForPlatform(pf, "clMemBlockingFreeINTEL"); clFinish(q); f(ctx, p); }      // blocking: the other kind gives the memory back only when the driver next feels like it
void *g_alloc(size_t n, int host) {                                 // host: also visible to the CPU
  cl_int e; void *p = host ? host_alloc(ctx, 0, n, 4096, &e) : dev_alloc(ctx, dev, 0, n, 4096, &e); if (e || !p) { fail("out of memory", e); return 0; }
  if (host) return p; cl_int (*fill)(cl_command_queue, void *, const void *, size_t, size_t, cl_uint, const cl_event *, cl_event *) = clGetExtensionFunctionAddressForPlatform(pf, "clEnqueueMemFillINTEL"); int z = 0; if ((e = fill(q, p, &z, 4, n & ~3ul, 0, 0, 0)) || (e = clFinish(q))) { g_free(p); fail("out of memory", e); return 0; } return p;
}
// a second view of memory from g_alloc for kernel arguments of kind 'm'. how 1: reads bypass the GPU cache, so that a flood of weights does not push out everything else
void *g_view(void *p, size_t n, int how) {
  cl_int e; cl_mem_properties a[] = {0x10001 /* CL_MEM_FLAGS_INTEL */, how == 1 ? 1ul << 25 : 1ul << 18 /* locally uncached: surface state, resource */, 0}, b[] = {0x4218, 1, 0};
  cl_mem m = clCreateBufferWithProperties(ctx, how == 0 ? 0 : how == 3 ? b : a, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, n, p, &e); if (e) { fail("view", e); return 0; } return m;
}
int g_count(void) { return nc; }
int g_skip(const char *name, int a, int b, int off) { int n = 0; for (int i = a; i < b; i++) if (!strcmp(names[cmds[i].name], name)) { cmds[i].off = off; n++; } return n; }      // for measuring: leave a kernel out
// args: per argument a kind ('p' pointer, 'i' int, '4' int4, 'l' local bytes) and a value (int4: pointer to 4 ints)
int g_add(const char *name, const char *kinds, const int64_t *v, long gx, long gy, long lx, int per, int with_previous, int lo, int hi) {
  cl_int e; if (nc == cap) { cap = cap ? cap * 2 : 256; cmds = realloc(cmds, cap * sizeof *cmds); ev = realloc(ev, cap * sizeof *ev); span = realloc(span, 2 * cap * sizeof *span); }
  Cmd *c = cmds + nc; c->k = clCreateKernel(prog, name, &e); if (e) return fail(name, e); c->gx = gx; c->gy = gy; c->lx = lx; c->per = per; c->lo = lo; c->hi = hi; c->alone = !with_previous; c->off = 0; c->from = 0; c->to = 1 << 30;
  for (int i = 0; kinds[i]; i++) { if (kinds[i] == 'p') e = setptr(c->k, i, (void *)v[i]); else if (kinds[i] == 'm') { cl_mem m = (cl_mem)v[i]; e = clSetKernelArg(c->k, i, sizeof m, &m); } else if (kinds[i] == 'i') { int x = v[i]; e = clSetKernelArg(c->k, i, 4, &x); } else if (kinds[i] == '4') e = clSetKernelArg(c->k, i, 16, (void *)v[i]); else e = clSetKernelArg(c->k, i, v[i], 0); if (e) { snprintf(msg, sizeof msg, "%s argument %d: %d", name, i, e); return -1; } }
  int j = 0; while (j < nn && strcmp(names[j], name)) j++; if (j == 256) return fail("too many kernel names", 0); if (j == nn) strncpy(names[nn++], name, 31); c->name = j; return nc++;
}
// gives argument i of a recorded command another value: 'p' pointer, 'i' int
int g_setarg(int c, int i, int kind, int64_t v) { int x = v; cl_int e = kind == 'p' ? setptr(cmds[c].k, i, (void *)v) : clSetKernelArg(cmds[c].k, i, 4, &x); return e ? fail(names[cmds[c].name], e) : 0; }
typedef cl_int (*copy_fn)(cl_command_queue, cl_bool, void *, const void *, size_t, cl_uint, const cl_event *, cl_event *);
int g_copy(void *to, const void *from, size_t n) { static copy_fn f; if (!f) f = (copy_fn)clGetExtensionFunctionAddressForPlatform(pf, "clEnqueueMemcpyINTEL"); cl_int e = f(q, CL_TRUE, to, from, n, 0, 0, 0); return e ? fail("copy", e) : 0; }
static struct { int a, b, T, z; double us; } seen[4096]; static struct { cl_event e; double t0; int k, a, b, T, profile, at; } sub[4]; static int ns; static double done_at;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec * 1e-3; }
// command i only runs at positions from..to-1; g_at: the position of the batches submitted from now on
static int at; void g_where(int i, int from, int to) { cmds[i].from = from; cmds[i].to = to; }
void g_at(int position) { at = position; }
static int zone(void) { int z = 0; for (int p = at; p > 6000; p -= p >> 2) z++; return z; }      // positions that take about as long as each other
static int runs(const Cmd *c, int T, int p) { return T >= c->lo && T <= c->hi && !c->off && p >= c->from && p < c->to; }
// queue commands a..b-1 (gy counts per `per` tokens, 0: once per batch) behind everything queued before; returns a ticket for g_wait. The first command is sent at
// once, so that the GPU works while the rest is being prepared
int g_submit(int a, int b, int T, int profile) {
  cl_command_queue Q = profile ? qp : q; cl_int e; int h = ns++ & 3, last = -1, sent = 0; if (sub[h].e) clReleaseEvent(sub[h].e); sub[h].e = 0; sub[h].t0 = now(); sub[h].a = a; sub[h].b = b; sub[h].T = T; sub[h].profile = profile; sub[h].at = at;
  for (int i = a; i < b; i++) if (runs(cmds + i, T, at)) last = i;
  for (int i = a; i <= last; i++) { Cmd *c = cmds + i; if (!runs(c, T, at)) continue; size_t g[2] = {c->gx, c->gy ? c->gy * ((T + c->per - 1) / c->per) : 1}, l[2] = {c->lx, 1};
    if (c->alone) clEnqueueBarrierWithWaitList(Q, 0, 0, 0); if ((e = clEnqueueNDRangeKernel(Q, c->k, 2, 0, g, l, 0, 0, profile ? ev + i : i == last ? &sub[h].e : 0))) return fail(names[c->name], e);
    sent++; if (sent == 1 || sent == 8 || sent == 40 || sent == 240) clFlush(Q); }
  if (profile && last >= 0) { sub[h].e = ev[last]; clRetainEvent(ev[last]); } clFlush(Q); int z = zone(); unsigned k = (a * 31u + b * 17u + T + z * 263u) & 4095; for (int t = 0; t < 64 && seen[k].b && !(seen[k].a == a && seen[k].b == b && seen[k].T == T && seen[k].z == z); t++) k = (k + 1) & 4095;
  if (seen[k].a != a || seen[k].b != b || seen[k].T != T || seen[k].z != z) { seen[k].a = a; seen[k].b = b; seen[k].T = T; seen[k].z = z; seen[k].us = 0; } sub[h].k = k; return h;
}
// sleep for most of the time it took before, then look every 25 us: the driver's own wait wakes up about 0.5 ms late
int g_wait(int h) {
  static int slack; if (!slack) { prctl(PR_SET_TIMERSLACK, 1000ul); slack = 1; } if (!sub[h].e) return 0; double t0 = sub[h].t0 > done_at ? sub[h].t0 : done_at /* it was queued behind another: count from the end of that one */, us = seen[sub[h].k].us * .93 - (now() - t0); cl_int st = CL_QUEUED; int looks = 0, slept = us > 0;
  for (;;) { if (us > 0) { struct timespec t = {us / 1e6, (long)(us * 1e3) % 1000000000}; nanosleep(&t, 0); } cl_int e = clGetEventInfo(sub[h].e, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof st, &st, 0); if (e || st < 0) return fail("run", e ? e : st); if (st == CL_COMPLETE) break; us = 25; looks++; }
  done_at = now(); if (looks) seen[sub[h].k].us = done_at - t0; else if (slept) seen[sub[h].k].us *= .5;      // done at the first look: slept too long, so look much earlier next time
  if (sub[h].profile) for (int i = sub[h].a; i < sub[h].b; i++) { int T = sub[h].T; if (!runs(cmds + i, T, sub[h].at)) { span[2 * i] = 0; continue; } cl_ulong s, t; clWaitForEvents(1, ev + i); clGetEventProfilingInfo(ev[i], CL_PROFILING_COMMAND_START, 8, &s, 0); clGetEventProfilingInfo(ev[i], CL_PROFILING_COMMAND_END, 8, &t, 0); ms[cmds[i].name] += (t - s) / 1e6; span[2 * i] = s; span[2 * i + 1] = t; clReleaseEvent(ev[i]); }
  return 0;
}
void g_drop(int a, int b) { for (int i = a; i < b; i++) if (cmds[i].k) { clReleaseKernel(cmds[i].k); cmds[i].k = 0; } }      // commands that will not run again
int g_run(int a, int b, int T, int profile) { int h = g_submit(a, b, T, profile); return h < 0 ? h : g_wait(h); }
const cl_ulong *g_spans(void) { return span; }                       // start and end of every command of the last profiled run, ns; start 0: did not run
const char *g_name(int i) { return names[cmds[i].name]; }
void g_clocks(cl_ulong *d, cl_ulong *h) { clGetDeviceAndHostTimer(dev, d, h); }     // GPU clock and CPU clock at the same moment, ns
int g_times(char *out, int n) { int o = 0; for (int i = 0; i < nn; i++) { o += snprintf(out + o, n - o, "%s %.3f\n", names[i], ms[i]); ms[i] = 0; } return o; }
