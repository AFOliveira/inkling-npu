# edits for mk.py: popular experts and rare ones at the same time in batches of more than 8 tokens. FRONT: threads per engine (of 4) that begin with the most popular expert
import os; FRONT = os.environ.get("FRONT", "1")
cl("  if (s < 8) { int o = sub_group_scan_exclusive_add(v), u = sub_group_scan_exclusive_add((int)(v > 0)), all = 0; for (int k = 0; k < 8; k++) { int y = S[264 + k]; all += y; if (k < s) { o += S[256 + k]; u += y; } }",
   "  if (s < 8) { int o = sub_group_scan_exclusive_add(v), u = 0, all = 0; for (int k = 0; k < 8; k++) { all += S[264 + k]; if (k < s) o += S[256 + k]; } if (v) LOOP for (int k = 0; k < 128; k++) { int w = S[k]; u += w > v || (w == v && k < me); }")
cl("// the same for large batches by counting: the order of an expert's pairs", "// the same for large batches by counting, the most popular expert first: the order of an expert's pairs")
cl('''SG kernel void upm(global const uchar *EW, global const half *ES, global const char *XE, global half *ZE, global int *P) {
  int ne = P[0]; for (;;) { NEXT(1, I / 2, 0)''', '''// Popular experts keep the arithmetic busy and rare ones the memory; one after the other they take turns, and each waits for the other. So FRONT of an engine's 4 threads begin with the most popular expert
// and the others with the rarest, until they meet. One counter for both ends: the upper 15 bits count pieces from the front, the lower 17 from the back
#ifndef FRONT
#define FRONT ''' + FRONT + '''
#endif
uint __builtin_IB_eu_thread_id(void);
#define ENDS int ne = P[0], back = (__builtin_IB_eu_thread_id() & 3) >= FRONT;
#define TAKE(counter, per, base) int v_ = 0; if (!L) v_ = atomic_add(P + counter, back ? 1 : 1 << 17); v_ = sub_group_broadcast(v_, 0); int f_ = (uint)v_ >> 17, b_ = v_ & 0x1FFFF; if (f_ + b_ >= ne * (per)) return; \\
  int c = back ? ne * (per) - 1 - b_ : f_, e = c / (per), at = c % (per); if (f_ > 30000) back = 1; int q[3] = {P[8 + 3 * e], P[9 + 3 * e], P[10 + 3 * e]}; global const uchar *W = EW + (long)q[0] * EXPERT + base + at * PIECE;
SG kernel void upm(global const uchar *EW, global const half *ES, global const char *XE, global half *ZE, global int *P) {
  ENDS for (;;) { TAKE(1, I / 2, 0)''')
cl("  int ne = P[0]; for (;;) { NEXT(2, H / 8, 2654208)", "  ENDS for (;;) { TAKE(2, H / 8, 2654208)")
