#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e3+t.tv_nsec/1e6;}
#define CK(x) do{cl_int e_=(x);if(e_){printf("%s -> %d\n",#x,e_);exit(1);}}while(0)
static const char*src=
"#pragma OPENCL EXTENSION cl_khr_fp16:enable\n"
"__attribute__((intel_reqd_sub_group_size(16))) kernel void rd(global const uint*W, global uint*o){size_t g=get_group_id(0);size_t n=get_num_groups(0);uint8 a=0;global const uint*p=W+g*BLK/4;for(int i=0;i<BLK/512;i++)a^=intel_sub_group_block_read8(p+i*128);o[g*16+get_sub_group_local_id()]=a.s0^a.s1^a.s2^a.s3^a.s4^a.s5^a.s6^a.s7;}\n";
int main(void){
  cl_platform_id p[4];cl_uint np=0;CK(clGetPlatformIDs(4,p,&np));cl_device_id d=0;for(cl_uint i=0;i<np;i++)if(!clGetDeviceIDs(p[i],CL_DEVICE_TYPE_GPU,1,&d,0))break;char s[8192];
  clGetDeviceInfo(d,CL_DEVICE_NAME,sizeof s,s,0);printf("%s ",s);cl_uint u;clGetDeviceInfo(d,CL_DEVICE_MAX_COMPUTE_UNITS,4,&u,0);printf("EUs %u ",u);clGetDeviceInfo(d,CL_DEVICE_MAX_CLOCK_FREQUENCY,4,&u,0);printf("%u MHz ",u);cl_ulong m;clGetDeviceInfo(d,CL_DEVICE_GLOBAL_MEM_SIZE,8,&m,0);printf("mem %.1f GiB ",m/1073741824.);clGetDeviceInfo(d,CL_DEVICE_MAX_MEM_ALLOC_SIZE,8,&m,0);printf("max alloc %.1f GiB\n",m/1073741824.);
  clGetDeviceInfo(d,CL_DEVICE_EXTENSIONS,sizeof s,s,0);printf("%s\n",s);
  cl_int e;cl_context c=clCreateContext(0,1,&d,0,0,&e);CK(e);cl_queue_properties qp[]={CL_QUEUE_PROPERTIES,CL_QUEUE_PROFILING_ENABLE,0};cl_command_queue q=clCreateCommandQueueWithProperties(c,d,qp,&e);CK(e);
  size_t N=512ul<<20;void*h=aligned_alloc(4096,N);for(size_t i=0;i<N/8;i++)((unsigned long*)h)[i]=i*0x9E3779B97F4A7C15ul;cl_mem W=clCreateBuffer(c,CL_MEM_USE_HOST_PTR|CL_MEM_READ_ONLY,N,h,&e);CK(e);cl_mem o=clCreateBuffer(c,CL_MEM_READ_WRITE,64<<20,0,&e);CK(e);
  cl_program pr=clCreateProgramWithSource(c,1,&src,0,&e);CK(e);e=clBuildProgram(pr,1,&d,"-DBLK=16384",0,0);if(e){clGetProgramBuildInfo(pr,d,CL_PROGRAM_BUILD_LOG,sizeof s,s,0);puts(s);return 1;}
  cl_kernel k=clCreateKernel(pr,"rd",&e);CK(e);CK(clSetKernelArg(k,0,sizeof W,&W));CK(clSetKernelArg(k,1,sizeof o,&o));
  for(int mb=32;mb<=512;mb*=4){size_t g=((size_t)mb<<20)/16384*16,l=16;double best=1e9,sum=0;for(int i=0;i<12;i++){double t=now();cl_event ev;CK(clEnqueueNDRangeKernel(q,k,1,0,&g,&l,0,0,&ev));clFinish(q);t=now()-t;if(t<best)best=t;if(i>3)sum+=t;}printf("read %d MB: best %.2f ms = %.0f GB/s, mean %.0f GB/s\n",mb,best,mb*1.048576/best,mb*1.048576/(sum/8));}
  size_t g=16,l=16;double t=now();for(int i=0;i<200;i++){clEnqueueNDRangeKernel(q,k,1,0,&g,&l,0,0,0);clFinish(q);}printf("round trip of a tiny kernel %.3f ms\n",(now()-t)/200);
}
