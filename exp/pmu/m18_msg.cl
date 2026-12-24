#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define SG __attribute__((intel_reqd_sub_group_size(16)))
#define END(a) if ((a) == 0x12345678) Y[get_global_id(0) & 63] = 1
#define X8(a) (a.s0 ^ a.s1 ^ a.s2 ^ a.s3 ^ a.s4 ^ a.s5 ^ a.s6 ^ a.s7)
SG kernel void m128(global const uchar *W, global int *Y, int kb) { uint a = 0; for (long i = (long)get_group_id(0) * kb * 1024, e = i + kb * 1024; i < e; i += 128) { uint2 v = intel_sub_group_block_read2((global const uint *)(W + i)); a ^= v.x ^ v.y; } END(a); }
SG kernel void m256(global const uchar *W, global int *Y, int kb) { uint a = 0; for (long i = (long)get_group_id(0) * kb * 1024, e = i + kb * 1024; i < e; i += 256) { ulong2 v = intel_sub_group_block_read_ul2((global const ulong *)(W + i)); ulong z = v.x ^ v.y; a ^= (uint)z ^ (uint)(z >> 32); } END(a); }
SG kernel void m512(global const uchar *W, global int *Y, int kb) { uint a = 0; for (long i = (long)get_group_id(0) * kb * 1024, e = i + kb * 1024; i < e; i += 512) { ulong4 v = intel_sub_group_block_read_ul4((global const ulong *)(W + i)); ulong z = v.x ^ v.y ^ v.z ^ v.w; a ^= (uint)z ^ (uint)(z >> 32); } END(a); }
SG kernel void u512(global const uchar *W, global int *Y, int kb) { uint a = 0; for (long i = (long)get_group_id(0) * kb * 1024, e = i + kb * 1024; i < e; i += 512) { uint8 v = intel_sub_group_block_read8((global const uint *)(W + i)); a ^= X8(v); } END(a); }
SG kernel void m1024(global const uchar *W, global int *Y, int kb) { uint a = 0; for (long i = (long)get_group_id(0) * kb * 1024, e = i + kb * 1024; i < e; i += 1024) { ulong8 v = intel_sub_group_block_read_ul8((global const ulong *)(W + i)); ulong z = X8(v); a ^= (uint)z ^ (uint)(z >> 32); } END(a); }
