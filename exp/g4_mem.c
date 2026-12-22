#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <sys/mman.h>
#include <time.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e3+t.tv_nsec/1e6;}
#define CK(x) do{cl_int e_=(x);if(e_){printf("%s -> %d\n",#x,e_);exit(1);}}while(0)
static const char*src=
"#define SG __attribute__((intel_reqd_sub_group_size(16)))\n"
"SG kernel void rd(global const uchar*W, global uint*o, global const int*ex, int n, int chunk, int msg, int way, global int*cnt){int per=3981312/chunk; uint8 a=0;"
" for(;;){int c=0; if(!get_sub_group_local_id()) c=atomic_inc(cnt); c=sub_group_broadcast(c,0); if(c>=n*per) break; int e=way? c%n : c/per, k= way? c/n : c%per; global const uchar*p=W+(long)ex[e]*3981312+(long)k*chunk;"
"  if(msg==512) for(int i=0;i<chunk;i+=512) a^=intel_sub_group_block_read8((global const uint*)(p+i)); else if(msg==256) for(int i=0;i<chunk;i+=256) a.lo^=intel_sub_group_block_read4((global const uint*)(p+i)); else for(int i=0;i<chunk;i+=128) a.s01^=intel_sub_group_block_read2((global const uint*)(p+i)); }"
" o[get_global_id(0)]=a.s0^a.s1^a.s2^a.s3^a.s4^a.s5^a.s6^a.s7;}\n"
"SG kernel void tiny(global uint*o){o[get_global_id(0)]+=1;}\n";
typedef void*(*hf)(cl_context,const intptr_t*,size_t,cl_uint,cl_int*);typedef void*(*df)(cl_context,cl_device_id,const intptr_t*,size_t,cl_uint,cl_int*);typedef cl_int(*sp)(cl_kernel,cl_uint,const void*);
int main(void){
  cl_platform_id p;CK(clGetPlatformIDs(1,&p,0));cl_device_id d;CK(clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,1,&d,0));cl_int e;cl_context c=clCreateContext(0,1,&d,0,0,&e);cl_command_queue q=clCreateCommandQueueWithProperties(c,d,0,&e);
  cl_program pr=clCreateProgramWithSource(c,1,&src,0,&e);char s[8192];if(clBuildProgram(pr,1,&d,"-cl-std=CL3.0",0,0)){clGetProgramBuildInfo(pr,d,CL_PROGRAM_BUILD_LOG,sizeof s,s,0);puts(s);return 1;}
  hf ha=clGetExtensionFunctionAddressForPlatform(p,"clHostMemAllocINTEL");df da=clGetExtensionFunctionAddressForPlatform(p,"clDeviceMemAllocINTEL");sp st=clGetExtensionFunctionAddressForPlatform(p,"clSetKernelArgMemPointerINTEL");
  size_t N=512ul<<20;cl_kernel k=clCreateKernel(pr,"rd",&e),t=clCreateKernel(pr,"tiny",&e);uint32_t*o=ha(c,0,1<<20,4096,&e);int*ex=ha(c,0,4096,4096,&e),*cnt=ha(c,0,4096,4096,&e);
  const char*nm[]={"USM host","USM device","malloc+huge pages"};
  for(int m=0;m<3;m++){void*W;if(m==0)W=ha(c,0,N,4096,&e);else if(m==1)W=da(c,d,0,N,4096,&e);else{W=mmap(0,N+(2<<20),3,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);W=(void*)(((uintptr_t)W+(2<<20)-1)&~((uintptr_t)(2<<20)-1));madvise(W,N,MADV_HUGEPAGE);}
    if(m!=1)memset(W,7,N);cl_mem mb=0;if(m==2){mb=clCreateBuffer(c,CL_MEM_USE_HOST_PTR,N,W,&e);CK(e);}
    printf("%-18s",nm[m]);int cs[][3]={{2304,256,0},{4608,512,0},{4608,512,1},{9216,512,0},{18432,512,0},{4608,128,0}};
    for(int v=0;v<6;v++)for(int th=1024;th>=1024;th/=2){double b=1e9,sum=0;int R=10;for(int i=0;i<R;i++){for(int j=0;j<8;j++)ex[j]=(i*37+j*17+m*5)%128;*cnt=0;if(mb)CK(clSetKernelArg(k,0,8,&mb));else CK(st(k,0,W));st(k,1,o);st(k,2,ex);int n=8;clSetKernelArg(k,3,4,&n);clSetKernelArg(k,4,4,&cs[v][0]);clSetKernelArg(k,5,4,&cs[v][1]);clSetKernelArg(k,6,4,&cs[v][2]);st(k,7,cnt);
      size_t g=th*16,l=16;double a=now();CK(clEnqueueNDRangeKernel(q,k,1,0,&g,&l,0,0,0));clFinish(q);a=now()-a;if(a<b)b=a;if(i>1)sum+=a;}printf(" %d/%d/%d: %.0f (mean %.0f)",cs[v][0],cs[v][1],cs[v][2],31.85/b,31.85/(sum/(R-2)));}puts(" GB/s");}
  st(t,0,o);size_t g=16,l=16;for(int r=0;r<3;r++){double a=now();for(int i=0;i<500;i++){clEnqueueNDRangeKernel(q,t,1,0,&g,&l,0,0,0);if(i%48==24)clFlush(q);}double b=now();clFinish(q);printf("500 dependent tiny kernels: queued in %.2f ms, done in %.2f ms\n",b-a,now()-a);}
  cl_queue_properties oo[]={CL_QUEUE_PROPERTIES,CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE,0};cl_command_queue q2=clCreateCommandQueueWithProperties(c,d,oo,&e);for(int r=0;r<2;r++){double a=now();for(int i=0;i<500;i++){clEnqueueNDRangeKernel(q2,t,1,0,&g,&l,0,0,0);if(i%2)clEnqueueBarrierWithWaitList(q2,0,0,0);}double b=now();clFinish(q2);printf("the same, two at a time: queued in %.2f ms, done in %.2f ms\n",b-a,now()-a);}
}
