// reads only: which order and size of requests gets the most out of the memory for the experts' weights?
#define SG __attribute__((intel_reqd_sub_group_size(16)))
#define END(a) if ((a) == 0x12345678) Y[get_global_id(0) & 63] = 1
#define L get_sub_group_local_id()
#define LOOP __attribute__((opencl_unroll_hint(1)))
#define ALL(i, n) __attribute__((opencl_unroll_hint(n))) for (int i = 0; i < (n); i++)
#define ESZ 3981312
#define R2(p) intel_sub_group_block_read2((global const uint *)(p))
#define R4(p) intel_sub_group_block_read_ul2((global const ulong *)(p))
inline int claim(global int *c) { int v = 0; if (!L) v = atomic_inc(c); return sub_group_broadcast(v, 0); }
#define ARGS global const uchar *W, global int *Y, global int *P
// P[0] counter, P[1] number of experts, P[8..] the experts
#define BASE(e) (W + (long)P[8 + (e)] * ESZ)
// pieces of S bytes in the order of a counter: K messages of 128 bytes at a time
#define SEQ2(NAME, S, K) SG kernel void NAME(ARGS) { uint a = 0; int n = P[1]; LOOP for (;;) { int c = claim(P), e = c / (ESZ / S), at = c % (ESZ / S); if (e >= n) break; global const uchar *p = BASE(e) + at * S; LOOP for (int k = 0; k < S; k += K * 128) { uint2 v[K]; ALL(i, K) v[i] = R2(p + k + i * 128); ALL(i, K) a ^= v[i].x ^ v[i].y; } } END(a); }
// the same with 256 bytes per message
#define SEQ4(NAME, S, K) SG kernel void NAME(ARGS) { uint a = 0; int n = P[1]; LOOP for (;;) { int c = claim(P), e = c / (ESZ / S), at = c % (ESZ / S); if (e >= n) break; global const uchar *p = BASE(e) + at * S; LOOP for (int k = 0; k < S; k += K * 256) { ulong2 v[K]; ALL(i, K) v[i] = R4(p + k + i * 256); ulong z = 0; ALL(i, K) z ^= v[i].x ^ v[i].y; a ^= (uint)z ^ (uint)(z >> 32); } } END(a); }
SEQ2(now, 4608, 4)          // as `experts1` does it: 9 rounds of 512 bytes
SEQ4(now256, 4608, 2)       // 9 rounds, 256 bytes per message
SEQ2(r3, 4608, 12)          // 3 rounds of 1.5 KB
SEQ4(r3_256, 4608, 6)
SEQ2(pg, 4096, 4)           // whole pages: 8 rounds
SEQ4(pg256, 4096, 4)        // 4 rounds of 1 KB
SEQ4(pg2, 4096, 8)          // 2 rounds of 2 KB
SEQ4(p2pg, 12288, 8)        // 3 pages, 2 KB at a time
SEQ2(big1, 4608, 36)        // everything at once (needs the large register file)
SEQ2(big3, 4608, 12)
SEQ4(bigpg, 4096, 16)
// 8 experts side by side instead of one after the other
SG kernel void side(ARGS) { uint a = 0; int n = P[1]; LOOP for (;;) { int c = claim(P); if (c >= n * 864) break; global const uchar *p = BASE(c % n) + c / n * 4608; LOOP for (int k = 0; k < 4608; k += 512) { uint2 v[4]; ALL(i, 4) v[i] = R2(p + k + i * 128); ALL(i, 4) a ^= v[i].x ^ v[i].y; } } END(a); }
// neighbouring threads far apart: piece c * 97 mod all
SG kernel void scatter(ARGS) { uint a = 0; int n = P[1], m = n * 864; LOOP for (;;) { int c = claim(P); if (c >= m) break; c = (int)((long)c * 5003 % m); global const uchar *p = BASE(c / 864) + c % 864 * 4608; LOOP for (int k = 0; k < 4608; k += 512) { uint2 v[4]; ALL(i, 4) v[i] = R2(p + k + i * 128); ALL(i, 4) a ^= v[i].x ^ v[i].y; } } END(a); }
// the first piece by thread number, no counter needed for it
SG kernel void own(ARGS) { uint a = 0; int n = P[1], c = get_group_id(0); LOOP for (;;) { if (c >= n * 864) break; global const uchar *p = BASE(c / 864) + c % 864 * 4608; LOOP for (int k = 0; k < 4608; k += 512) { uint2 v[4]; ALL(i, 4) v[i] = R2(p + k + i * 128); ALL(i, 4) a ^= v[i].x ^ v[i].y; } c = claim(P) + (int)get_num_groups(0); } END(a); }
SG kernel void reset(ARGS) { if (!L) P[0] = 0; }
