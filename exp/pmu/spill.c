// argv: source file, options. Per kernel: private and spill memory per lane/thread, register file, and optionally the assembly via IGC_ShaderDumpEnable
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
int main(int c, char **v) {
  FILE *f = fopen(v[1], "r"); static char s[1 << 20]; fread(s, 1, sizeof s - 1, f); const char *p = s; cl_platform_id pl; cl_device_id d; cl_int e; clGetPlatformIDs(1, &pl, 0); clGetDeviceIDs(pl, CL_DEVICE_TYPE_GPU, 1, &d, 0); cl_context x = clCreateContext(0, 1, &d, 0, 0, &e);
  cl_program g = clCreateProgramWithSource(x, 1, &p, 0, &e); e = clBuildProgram(g, 1, &d, v[2], 0, 0); static char log[1 << 16]; clGetProgramBuildInfo(g, d, CL_PROGRAM_BUILD_LOG, sizeof log, log, 0); if (e) { puts(log); return 1; }
  cl_kernel k[64]; cl_uint n; clCreateKernelsInProgram(g, 64, k, &n);
  for (cl_uint i = 0; i < n; i++) { char nm[64]; cl_ulong pr = 0, sp = 0; cl_uint r = 0; clGetKernelInfo(k[i], CL_KERNEL_FUNCTION_NAME, 64, nm, 0); clGetKernelWorkGroupInfo(k[i], d, CL_KERNEL_PRIVATE_MEM_SIZE, 8, &pr, 0); clGetKernelWorkGroupInfo(k[i], d, 0x4109, 8, &sp, 0); printf("%-12s private %6lu  spill %6lu\n", nm, pr, sp); }
  return 0; }
