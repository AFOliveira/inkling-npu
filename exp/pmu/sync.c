// cost of handing over from one kernel to the next, for ways of waiting. Uses its own context.
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec * 1e-3; }
static const char *src = "__attribute__((intel_reqd_sub_group_size(16))) kernel void nop(global int *p, int k) { if (k == 12345) p[0] = 1; }\n"
"__attribute__((intel_reqd_sub_group_size(16))) kernel void one(global int *p, int k) { if (!get_global_id(0)) p[k] += 1; }\n"
"__attribute__((intel_reqd_sub_group_size(16))) kernel void slm(global int *p, int k, local int *s) { s[get_local_id(0)] = k; barrier(CLK_LOCAL_MEM_FENCE); if (s[(get_local_id(0) + 16) % get_local_size(0)] == 12345) p[0] = 1; }\n";
int main(void) {
  cl_platform_id p; cl_device_id d; cl_int e; clGetPlatformIDs(1, &p, 0); clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &d, 0); cl_context c = clCreateContext(0, 1, &d, 0, 0, &e); cl_program g = clCreateProgramWithSource(c, 1, &src, 0, &e); e = clBuildProgram(g, 1, &d, "-cl-std=CL3.0", 0, 0); if (e) { char b[4000]; clGetProgramBuildInfo(g, d, CL_PROGRAM_BUILD_LOG, 4000, b, 0); puts(b); return 1; }
  void *(*da)(cl_context, cl_device_id, const intptr_t *, size_t, cl_uint, cl_int *) = clGetExtensionFunctionAddressForPlatform(p, "clDeviceMemAllocINTEL"); cl_int (*sp)(cl_kernel, cl_uint, const void *) = clGetExtensionFunctionAddressForPlatform(p, "clSetKernelArgMemPointerINTEL"); void *m = da(c, d, 0, 1 << 20, 4096, &e);
  cl_queue_properties oo[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, CL_QUEUE_PRIORITY_KHR, CL_QUEUE_PRIORITY_LOW_KHR, 0}, io[] = {CL_QUEUE_PRIORITY_KHR, CL_QUEUE_PRIORITY_LOW_KHR, 0}, on[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, 0};
  cl_command_queue q[3] = {clCreateCommandQueueWithProperties(c, d, oo, &e), clCreateCommandQueueWithProperties(c, d, io, &e), clCreateCommandQueueWithProperties(c, d, on, &e)}; const char *qn[3] = {"out of order, low priority", "in order, low priority", "out of order, normal priority"}, *wn[4] = {"no waiting", "barrier", "event of the one before", "barrier every 2nd"};
  struct { const char *n, *k; size_t gx, lx; } K[] = {{"1 thread", "nop", 16, 16}, {"1 thread that writes", "one", 16, 16}, {"1024 threads", "nop", 16384, 16}, {"18 threads, one group, local memory", "slm", 288, 288}, {"64 threads", "one", 1024, 16}}; int N = 400;
  for (int i = 0; i < 5; i++) for (int j = 0; j < 3; j++) for (int w = 0; w < 4; w++) {
    if (j == 1 && w) continue; cl_kernel k = clCreateKernel(g, K[i].k, &e); sp(k, 0, m); int a = 7; clSetKernelArg(k, 1, 4, &a); if (!strcmp(K[i].k, "slm")) clSetKernelArg(k, 2, 4 * 288, 0); double t[2]; int n[2] = {N / 4, N};
    for (int h = 0; h < 2; h++) { double best = 1e9; for (int r = 0; r < 15; r++) { cl_event ev = 0, nv; double s = now(); for (int x = 0; x < n[h]; x++) { if (w == 1 || (w == 3 && x % 2)) clEnqueueBarrierWithWaitList(q[j], 0, 0, 0); e = clEnqueueNDRangeKernel(q[j], k, 1, 0, &K[i].gx, &K[i].lx, w == 2 && ev ? 1 : 0, w == 2 && ev ? &ev : 0, w == 2 ? &nv : 0); if (e) { printf("error %d\n", e); return 1; } if (w == 2) { if (ev) clReleaseEvent(ev); ev = nv; } if (x % 48 == 24) clFlush(q[j]); } clFinish(q[j]); s = now() - s; if (s < best) best = s; if (ev) clReleaseEvent(ev); } t[h] = best; }
    printf("%-36s %-30s %-24s %6.2f us each\n", K[i].n, qn[j], wn[w], (t[1] - t[0]) / (n[1] - n[0])); fflush(stdout); }
  return 0;
}
