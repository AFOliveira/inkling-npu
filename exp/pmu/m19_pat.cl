#define SG __attribute__((intel_reqd_sub_group_size(16)))
#define END(a) if ((a) == 0x12345678) Y[get_global_id(0) & 63] = 1
#define X8(a) (a.s0 ^ a.s1 ^ a.s2 ^ a.s3 ^ a.s4 ^ a.s5 ^ a.s6 ^ a.s7)
#define L get_sub_group_local_id()
inline uint r128(global const uchar *p) { uint2 v = intel_sub_group_block_read2((global const uint *)p); return v.x ^ v.y; }
inline uint r256(global const uchar *p) { ulong2 v = intel_sub_group_block_read_ul2((global const ulong *)p); ulong z = v.x ^ v.y; return (uint)z ^ (uint)(z >> 32); }
inline int claim(global int *c) { int v = 0; if (!L) v = atomic_inc(c); return sub_group_broadcast(v, 0); }
#define E(e) (W + (long)P[8 + e] * 3981312)
// up as it is: claims of 2 + 2 rows, block by block across the 4 rows
SG kernel void up0(global const uchar *W, global int *Y, global int *P) { uint a = 0; for (;;) { int c = claim(P), e = c / 576, r = c % 576 * 2; if (e >= 8) break; global const uchar *p = E(e) + r * 1152; for (int k = 0; k < 9; k++) a ^= r128(p + k * 128) ^ r128(p + 1152 + k * 128) ^ r128(p + 1327104 + k * 128) ^ r128(p + 1328256 + k * 128); } END(a); }
// without the counter: rows by thread number
SG kernel void upfix(global const uchar *W, global int *Y, global int *P) { uint a = 0; for (int c = get_group_id(0); c < 4608; c += get_num_groups(0)) { int e = c / 576, r = c % 576 * 2; global const uchar *p = E(e) + r * 1152; for (int k = 0; k < 9; k++) a ^= r128(p + k * 128) ^ r128(p + 1152 + k * 128) ^ r128(p + 1327104 + k * 128) ^ r128(p + 1328256 + k * 128); } END(a); }
// one thread per claim, no loop: 4608 groups
SG kernel void upone(global const uchar *W, global int *Y, global int *P) { uint a = 0; int c = get_group_id(0), e = c / 576, r = c % 576 * 2; global const uchar *p = E(e) + r * 1152; for (int k = 0; k < 9; k++) a ^= r128(p + k * 128) ^ r128(p + 1152 + k * 128) ^ r128(p + 1327104 + k * 128) ^ r128(p + 1328256 + k * 128); END(a); }
// 4 rows next to each other
SG kernel void upadj(global const uchar *W, global int *Y, global int *P) { uint a = 0; for (;;) { int c = claim(P), e = c / 576, r = c % 576 * 4; if (e >= 8) break; global const uchar *p = E(e) + r * 1152; for (int k = 0; k < 9; k++) a ^= r128(p + k * 128) ^ r128(p + 1152 + k * 128) ^ r128(p + 2304 + k * 128) ^ r128(p + 3456 + k * 128); } END(a); }
// 4 neighbouring rows, read front to back
SG kernel void upseq(global const uchar *W, global int *Y, global int *P) { uint a = 0; for (;;) { int c = claim(P), e = c / 576, r = c % 576 * 4; if (e >= 8) break; global const uchar *p = E(e) + r * 1152; for (int k = 0; k < 36; k += 4) a ^= r128(p + k * 128) ^ r128(p + 128 + k * 128) ^ r128(p + 256 + k * 128) ^ r128(p + 384 + k * 128); } END(a); }
// the same with 256-byte messages
SG kernel void upseq2(global const uchar *W, global int *Y, global int *P) { uint a = 0; for (;;) { int c = claim(P), e = c / 576, r = c % 576 * 4; if (e >= 8) break; global const uchar *p = E(e) + r * 1152; for (int k = 0; k < 18; k += 2) a ^= r256(p + k * 256) ^ r256(p + 256 + k * 256); } END(a); }
SG kernel void upone2(global const uchar *W, global int *Y, global int *P) { uint a = 0; int c = get_group_id(0), e = c / 576, r = c % 576 * 4; global const uchar *p = E(e) + r * 1152; for (int k = 0; k < 18; k += 2) a ^= r256(p + k * 256) ^ r256(p + 256 + k * 256); END(a); }
// 8 neighbouring rows per claim
SG kernel void up8(global const uchar *W, global int *Y, global int *P) { uint a = 0; for (;;) { int c = claim(P), e = c / 288, r = c % 288 * 8; if (e >= 8) break; global const uchar *p = E(e) + r * 1152; for (int k = 0; k < 36; k += 2) a ^= r256(p + k * 256) ^ r256(p + 256 + k * 256); } END(a); }
SG kernel void reset(global const uchar *W, global int *Y, global int *P) { if (!L) P[0] = 0; }
inline uint r64(global const uchar *p) { return intel_sub_group_block_read((global const uint *)p); }
#define DN(n) global const uchar *p = E(e) + 2654208 + r * 576
// down as it is: 8 rows of 576 bytes, 64 bytes of each in turn
SG kernel void dn0(global const uchar *W, global int *Y, global int *P) { uint a = 0; for (;;) { int c = claim(P), e = c / 288, r = c % 288 * 8; if (e >= 8) break; DN(0); for (int k = 0; k < 9; k++) for (int i = 0; i < 8; i++) a ^= r64(p + i * 576 + k * 64); } END(a); }
// front to back, 128 bytes at a time, 4 in flight
SG kernel void dn1(global const uchar *W, global int *Y, global int *P) { uint a = 0; for (;;) { int c = claim(P), e = c / 288, r = c % 288 * 8; if (e >= 8) break; DN(0); for (int k = 0; k < 36; k += 4) a ^= r128(p + k * 128) ^ r128(p + 128 + k * 128) ^ r128(p + 256 + k * 128) ^ r128(p + 384 + k * 128); } END(a); }
// pairs of rows, 128 bytes: 9 blocks per pair
SG kernel void dn2(global const uchar *W, global int *Y, global int *P) { uint a = 0; for (;;) { int c = claim(P), e = c / 288, r = c % 288 * 8; if (e >= 8) break; DN(0); for (int k = 0; k < 9; k++) for (int i = 0; i < 4; i++) a ^= r128(p + i * 1152 + k * 128); } END(a); }
