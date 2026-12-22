// Thin OpenCL layer: shared memory, a list of kernel calls recorded once, and running that list for a batch of T tokens.
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
typedef void *(*alloc_fn)(cl_context, const intptr_t *, size_t, cl_uint, cl_int *); typedef void *(*alloc_dev_fn)(cl_context, cl_device_id, const intptr_t *, size_t, cl_uint, cl_int *); typedef cl_int (*setptr_fn)(cl_kernel, cl_uint, const void *);
static cl_platform_id pf; static cl_device_id dev; static cl_context ctx; static cl_command_queue q, qp; static cl_program prog; static alloc_fn host_alloc; static alloc_dev_fn dev_alloc; static setptr_fn setptr;
typedef struct { cl_kernel k; size_t gx, gy, lx; int name, alone, per, lo, hi; } Cmd; static Cmd *cmds; static int nc, cap; static char names[64][32], msg[65536]; static int nn; static double ms[64]; static cl_event *ev;
const char *g_msg(void) { return msg; }
static int fail(const char *w, cl_int e) { snprintf(msg, sizeof msg, "%s: OpenCL error %d", w, e); return -1; }
int g_init(const char *src, const char *opts, const char *cache) {
  cl_platform_id p[8]; cl_uint n = 0; cl_int e; if (clGetPlatformIDs(8, p, &n) || !n) return fail("no OpenCL driver", 0);
  for (cl_uint i = 0; i < n && !dev; i++) if (!clGetDeviceIDs(p[i], CL_DEVICE_TYPE_GPU, 1, &dev, 0)) pf = p[i]; else dev = 0;
  if (!dev) return fail("no GPU", 0);
  ctx = clCreateContext(0, 1, &dev, 0, 0, &e); if (e) return fail("context", e);
  // out of order with explicit barriers: a dependent kernel costs 4 us that way, 35 us in an in-order queue. Low priority: the desktop goes first
  cl_queue_properties lo[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, CL_QUEUE_PRIORITY_KHR, CL_QUEUE_PRIORITY_LOW_KHR, 0}, pr[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
  q = clCreateCommandQueueWithProperties(ctx, dev, lo, &e); if (e) return fail("queue", e); qp = clCreateCommandQueueWithProperties(ctx, dev, pr, &e); if (e) return fail("queue", e);
  host_alloc = (alloc_fn)clGetExtensionFunctionAddressForPlatform(pf, "clHostMemAllocINTEL"); dev_alloc = (alloc_dev_fn)clGetExtensionFunctionAddressForPlatform(pf, "clDeviceMemAllocINTEL"); setptr = (setptr_fn)clGetExtensionFunctionAddressForPlatform(pf, "clSetKernelArgMemPointerINTEL"); if (!host_alloc || !dev_alloc || !setptr) return fail("no shared memory support", 0);
  FILE *f = fopen(cache, "rb"); if (f) { fseek(f, 0, SEEK_END); size_t sz = ftell(f); rewind(f); unsigned char *b = malloc(sz); const unsigned char *cb = b; if (fread(b, 1, sz, f) == sz) { prog = clCreateProgramWithBinary(ctx, 1, &dev, &sz, &cb, 0, &e); if (e || clBuildProgram(prog, 1, &dev, opts, 0, 0)) prog = 0; } fclose(f); free(b); if (prog) return 0; }
  prog = clCreateProgramWithSource(ctx, 1, &src, 0, &e); if (e) return fail("program", e);
  e = clBuildProgram(prog, 1, &dev, opts, 0, 0); clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof msg, msg, 0); if (e) return -2;
  size_t sz; clGetProgramInfo(prog, CL_PROGRAM_BINARY_SIZES, sizeof sz, &sz, 0); unsigned char *b = malloc(sz); clGetProgramInfo(prog, CL_PROGRAM_BINARIES, sizeof b, &b, 0); if ((f = fopen(cache, "wb"))) { fwrite(b, 1, sz, f); fclose(f); } free(b); return 0;
}
void *g_alloc(size_t n, int host) {                                 // host: also visible to the CPU
  cl_int e; void *p = host ? host_alloc(ctx, 0, n, 4096, &e) : dev_alloc(ctx, dev, 0, n, 4096, &e); if (e || !p) { fail("out of memory", e); return 0; }
  if (host) return p; cl_int (*fill)(cl_command_queue, void *, const void *, size_t, size_t, cl_uint, const cl_event *, cl_event *) = clGetExtensionFunctionAddressForPlatform(pf, "clEnqueueMemFillINTEL"); int z = 0; fill(q, p, &z, 4, n & ~3ul, 0, 0, 0); clFinish(q); return p;
}
// args: per argument a kind ('p' pointer, 'i' int, '4' int4, 'l' local bytes) and a value (int4: pointer to 4 ints)
int g_add(const char *name, const char *kinds, const int64_t *v, long gx, long gy, long lx, int per, int with_previous, int lo, int hi) {
  cl_int e; if (nc == cap) { cap = cap ? cap * 2 : 256; cmds = realloc(cmds, cap * sizeof *cmds); ev = realloc(ev, cap * sizeof *ev); }
  Cmd *c = cmds + nc; c->k = clCreateKernel(prog, name, &e); if (e) return fail(name, e); c->gx = gx; c->gy = gy; c->lx = lx; c->per = per; c->lo = lo; c->hi = hi; c->alone = !with_previous;
  for (int i = 0; kinds[i]; i++) { if (kinds[i] == 'p') e = setptr(c->k, i, (void *)v[i]); else if (kinds[i] == 'i') { int x = v[i]; e = clSetKernelArg(c->k, i, 4, &x); } else if (kinds[i] == '4') e = clSetKernelArg(c->k, i, 16, (void *)v[i]); else e = clSetKernelArg(c->k, i, v[i], 0); if (e) { snprintf(msg, sizeof msg, "%s argument %d: %d", name, i, e); return -1; } }
  int j = 0; while (j < nn && strcmp(names[j], name)) j++; if (j == nn) strncpy(names[nn++], name, 31); c->name = j; return nc++;
}
typedef cl_int (*copy_fn)(cl_command_queue, cl_bool, void *, const void *, size_t, cl_uint, const cl_event *, cl_event *);
int g_copy(void *to, const void *from, size_t n) { static copy_fn f; if (!f) f = (copy_fn)clGetExtensionFunctionAddressForPlatform(pf, "clEnqueueMemcpyINTEL"); cl_int e = f(q, CL_TRUE, to, from, n, 0, 0, 0); return e ? fail("copy", e) : 0; }
int g_run(int a, int b, int T, int profile) {                       // commands a..b-1; gy counts per `per` tokens (0: once per batch)
  cl_command_queue Q = profile ? qp : q; cl_int e;
  for (int i = a; i < b; i++) { Cmd *c = cmds + i; if (T < c->lo || T > c->hi) continue; size_t g[2] = {c->gx, c->gy ? c->gy * ((T + c->per - 1) / c->per) : 1}, l[2] = {c->lx, 1}; if (c->alone && i > a && !profile) clEnqueueBarrierWithWaitList(Q, 0, 0, 0); if ((e = clEnqueueNDRangeKernel(Q, c->k, 2, 0, g, l, 0, 0, profile ? ev + i : 0))) return fail(names[c->name], e); if (i % 48 == 24) clFlush(Q); }
  if ((e = clFinish(Q))) return fail("run", e);
  if (profile) for (int i = a; i < b; i++) { if (T < cmds[i].lo || T > cmds[i].hi) continue; cl_ulong s, t; clGetEventProfilingInfo(ev[i], CL_PROFILING_COMMAND_START, 8, &s, 0); clGetEventProfilingInfo(ev[i], CL_PROFILING_COMMAND_END, 8, &t, 0); ms[cmds[i].name] += (t - s) / 1e6; clReleaseEvent(ev[i]); } return 0;
}
int g_times(char *out, int n) { int o = 0; for (int i = 0; i < nn; i++) { o += snprintf(out + o, n - o, "%s %.3f\n", names[i], ms[i]); ms[i] = 0; } return o; }
