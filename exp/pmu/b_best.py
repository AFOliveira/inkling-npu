# track B against src: up, act and down of 1..8 tokens in one kernel without barriers.   python exp/pmu/mk.py NAME < exp/pmu/b_best.py
import re
c = F["gpu.cl"]
def cut(a, b, new, keep=0):
    global c
    assert c.count(a) == 1, (a[:80], c.count(a)); i = c.index(a); j = c.index(b, i); c = c[:i] + new + c[j + (0 if keep else len(b)):]
def r(a, b, n=1):
    global c
    assert c.count(a) == n, (a[:80], c.count(a)); c = c.replace(a, b)
# the separate kernels for up to 8 tokens go
cut("#else\n#define EACH(k1, k2, k4, k8) { int k = 0, n = q[2];", "#endif\n", "#endif\n")
cut("#else\nSG kernel void down(global const uchar *EW", "// weighted sum of each token's experts, short convolution, new state", r'''#else
// Up to 8 tokens: up, activations and down in one kernel. A barrier between them would leave the memory idle three times per layer visit: until the last thread has ended, the next ones have started
// and their first weights have come. Pieces are handed out in the order of the experts, so the activations a `down` piece needs are nearly always long there.
// How a thread knows: an activation not calculated yet reads as NONE, which no result can be (every `up` piece writes NONE into the other buffer, ZN, for the next visit). P[FLAG + pair] is the visit whose
// 8-bit activations are ready, P[DONE] how many pairs are. Waiting threads look with plain loads past L1: atomics on the line of the work counters made everything 6% slower. An acquire fence where nothing
// old can be in L1 costs 5%, because it empties L1 for all threads of the core.
// Nothing depends on how threads are scheduled: after LONG looks a thread calculates what is missing itself (exp/pmu/b_fault.py)
#define NONE 0x7FFF
#define LONG 2000
#define FLAG 2448
#define BACK 2
#define ACQUIRE atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
#define RELEASE atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
uint __builtin_IB_lsc_load_global_uint(const global uint *base, int off, int cache);
#define PEEK(p, v) { int v_ = 0; if (!L) v_ = __builtin_IB_lsc_load_global_uint((const global uint *)(p), 0, 2); v = sub_group_broadcast(v_, 0); }
#define CLEAR(p) ZN[(p) * I + ZAT(r)] = ZN[(p) * I + ZAT(r + 1)] = as_half((ushort)NONE);
// largest activation of each lane (72 columns) of a pair as bits; NONE: not all there yet
inline ushort top9(global const half *Z) {
  ushort8 y[9]; for (int c = 0; c < 9; c++) y[c] = intel_sub_group_block_read_us8((global const ushort *)(Z + c * 128)); ushort8 m = 0; for (int c = 0; c < 9; c++) m = max(m, y[c] & (ushort8)0x7FFF); ushort4 z = max(m.lo, m.hi); z.lo = max(z.lo, z.hi); return max(z.s0, z.s1);
}
// expert id, pair at place j of the list: waits until the pair's activations are complete; MISSING: the rows a thread that has waited too long calculates itself
inline ushort complete(global const uchar *EW, global const half *ES, global const char *XE, global half *ZE, global const int *P, int id, int j) {
  global const half *Z = ZE + P[400 + j] * I; ushort top; LOOP for (int i = 0;; i++) { top = top9(Z); if (sub_group_reduce_max(convert_uint(top)) < NONE) return max(top, as_ushort(2e-3h));
    if (i >= LONG) { int q[3] = {id, j, 1}, k = 0; global const half *sc = ES + id * 2 * H; LOOP for (int m = 0; m < I / 2; m++) if (as_ushort(Z[ZAT(m * 2)]) == NONE || as_ushort(Z[ZAT(m * 2 + 1)]) == NONE) { int r = m * 2; global const uchar *W = EW + (long)id * EXPERT + m * PIECE; UPN(1, 1, ) } }
    ACQUIRE }
}
#define SCALES half h_ = as_half(top), q_ = 127 / h_ * .9995f; float b = h_; b /= 127;      /* 8 bits with a scale per lane, as `act` */
#define BYTES(y, c) half8 y = rint(RH8(Z + (c) * 128) * (half8)q_); uint2 y##b = (uint2)(as_uint(convert_char4(y.lo)), as_uint(convert_char4(y.hi)));
inline void ready(global const uchar *EW, global const half *ES, global const char *XE, global half *ZE, global char *ZI, global int *P, global const int *ID, int j, int stamp) {
  int p = P[400 + j]; global const half *Z = ZE + p * I; global char *d = ZI + p * ZROW; ushort top = complete(EW, ES, XE, ZE, P, ID[p], j); SCALES intel_sub_group_block_write((global uint *)(d + I), as_uint(b));
  LOOP for (int c = 0; c < 9; c++) { BYTES(y, c) intel_sub_group_block_write2((global uint *)(d + c * 128), yb); }
  RELEASE if (!L && atomic_xchg(P + FLAG + p, stamp) != stamp) atomic_inc(P + DONE);
}
#define READY(j) ready(EW, ES, XE, ZE, ZI, P, ID, j, stamp);
#define EXPERT_OF(c, per) int e = (c) / (per), at = (c) % (per); if (e >= ne) break; int q[3] = {P[8 + 3 * e], P[9 + 3 * e], P[10 + 3 * e]}, k = 0, n = q[2];
// Whoever begins an expert also does the activations of the one BACK before it. The number with which a thread learns that `up` is over is its own: with it, it takes one of the last pairs and its first `down` piece
#define EXPERTS(NAME, UPS, DOWNS) SG kernel void NAME(global const uchar *EW, global const half *ES, global const char *XE, global half *ZE, global half *ZN, global char *ZI, global float *YE, global int *P, int stamp, global const int *U, global const int *ID) { \
  int ne = P[0], np = U[0] * 8, turn, seen = -1, all = 0; \
  LOOP for (;;) { int c = claim(P + 1); turn = c - ne * (I / 2); EXPERT_OF(c, I / 2) int r = at * 2; global const uchar *W = EW + (long)q[0] * EXPERT + at * PIECE; global const half *sc = ES + q[0] * 2 * H; UPS \
    if (!L) for (int i = 0; i < n; i++) CLEAR(P[400 + q[1] + i]) if (e >= BACK && at < P[10 + 3 * (e - BACK)]) READY(P[9 + 3 * (e - BACK)] + at) } \
  int rest = P[9 + 3 * max(0, ne - BACK)] + turn; if (rest < np) READY(rest) \
  LOOP for (int c = turn;; c = claim(P + 2)) { EXPERT_OF(c, H / 8) int r = at * 8; global const uchar *W = EW + (long)q[0] * EXPERT + 2654208 + at * PIECE; global const half *sc = ES + q[0] * 2 * H + H; \
    if (!all && c != turn) { PEEK(P + DONE, all) all = all == np; } \
    if (!all && e != seen) { LOOP for (int i = 0; i < n; i++) { int v; LOOP for (int w = 0;; w++) { PEEK(P + FLAG + P[400 + q[1] + i], v) if (v == stamp) break; if (w >= LONG) { READY(q[1] + i) break; } } } seen = e; } \
    DOWNS } }
#define D4 { DOWNN(4, 4, 0, 4, ) DOWNN(4, 4, 4, 4, ) }
#define D8 { DOWNN(8, 4, 0, 4, ALSOD(4, 4, 8)) DOWNN(8, 4, 4, 4, ALSOD(4, 4, 8)) }
EXPERTS(experts2, if (n == 1) UPN(1, 1, ) else UPN(2, 2, ), if (n == 1) DOWNN(1, 8, 0, 1, ) else DOWNN(2, 8, 0, 2, ))
EXPERTS(experts4, if (n == 1) UPN(1, 1, ) else if (n == 2) UPN(2, 2, ) else UPN(4, 3, ALSO(4, XU, 3, 4)), if (n == 1) DOWNN(1, 8, 0, 1, ) else if (n == 2) DOWNN(2, 8, 0, 2, ) else D4)
EXPERTS(experts8, if (n == 1) UPN(1, 1, ) else if (n == 2) UPN(2, 2, ) else if (n <= 4) UPN(4, 3, ALSO(4, XU, 3, 4)) else UPN(8, 3, ALSO(4, XU, 3, 6) ALSO(4, XU, 6, 8)), if (n == 1) DOWNN(1, 8, 0, 1, ) else if (n == 2) DOWNN(2, 8, 0, 2, ) else if (n <= 4) D4 else D8)
// A single token, which is most of the time when guessing does not pay: 8 experts with one pair each, and every `down` piece does the activations itself, which needs no flags
SG kernel void experts1(global const uchar *EW, global const half *ES, global const char *XE, global half *ZE, global half *ZN, global float *YE, global int *P) {
  int ne = 8, turn; LOOP for (;;) { int c = claim(P + 1); turn = c - ne * (I / 2); EXPERT_OF(c, I / 2) int r = at * 2; global const uchar *W = EW + (long)q[0] * EXPERT + at * PIECE; global const half *sc = ES + q[0] * 2 * H; UPN(1, 1, ) if (!L) CLEAR(q[1]) }
  LOOP for (int c = turn;; c = claim(P + 2)) { EXPERT_OF(c, H / 8) int r = at * 8, a[8][1]; global const uchar *W = EW + (long)q[0] * EXPERT + 2654208 + at * PIECE; global const half *sc = ES + q[0] * 2 * H + H, *Z = ZE + q[1] * I; ushort top = complete(EW, ES, XE, ZE, P, q[0], q[1]); SCALES
    ZERO(8, 1) LOOP for (int c = 0; c < 9; c++) { uint2 u[4], w[4]; for (int i = 0; i < 4; i++) u[i] = RU2(W + c * 512 + i * 128); BYTES(y, c) uint2 x[1] = {yb}; UNPACK(4) DOTD(8, 0, 1) }
    for (int i = 0; i < 8; i++) { float v = sub_group_reduce_add(convert_float(a[i][0]) * b) * convert_float(sc[r + i]); if (!L) YE[q[1] * H + r + i] = v; } }
}
// before the first visit: no activations and no flags from the batch before
SG kernel void wipe(global half *Z, global int *P) { int p = get_group_id(1); WH8(Z + get_group_id(0) * 128 + p * I, as_half8((ushort8)NONE)); if (!L) P[FLAG + p] = 0; }
''', keep=1)
r("P[0] = 8; P[1] = P[2] = 0;", "P[0] = 8; P[1] = 0; P[2] = THREADS;"); r("P[0] = all; P[1] = P[2] = 0; }\n}", "P[0] = all; P[1] = P[DONE] = 0; P[2] = THREADS; }\n}")
r("inline int claim(global int *c)", "inline int claim(global int *c)"); r("#define KVB 2112\n", "#define KVB 2112\n#define THREADS 1024                              /* of the kernels `experts`: each one's first `down` piece is the number it got when `up` ran out, so the counter begins behind them */\n#define DONE 2976\n")
F["gpu.cl"] = c
py("P, GX, GS, GZ, RO = ", "P, GX, GS, GZ, RO, ZO = "); py("D(400 + MT * 8, t=np.int32)", "D(400 + MT * 8 + 1024, t=np.int32)"); py("D(4, MT, 64), D(MT, 128)", "D(4, MT, 64), D(MT, 128), D(64, 1152, t=h2)")
py("            if v == 0: fetch(0, 34, 0, 1)", '            if v == 0: fetch(0, 34, 0, 1); add("wipe", (ZE, P), 9 * 16, 8, 16, par=1, hi=8)')
py('''add("up1", (EV, ES, XE, ZE, P), 1024 * 16, 0, 16, 1, v < 47, 1, 1); add("act", (ZE, ZI), 8 * 16, 1, 16, lo=1, hi=1); add("down1", (EV, ES, ZI, YE, P), 1024 * 16, 0, 16, 1, 0, 1, 1)''',
   '''two_ = (ZO, ZE) if v & 1 else (ZE, ZO); add("experts1", (EV, ES, XE, *two_, YE, P), 1024 * 16, 0, 16, 1, v < 47, 1, 1)
            for n, a, b in ((2, 2, 2), (4, 3, 4), (8, 5, 8)): add(f"experts{n}", (EV, ES, XE, *two_, ZI, YE, P, i(v + 1), U, ID), 1024 * 16, 0, 16, 1, v < 47, a, b)''')
py('''            for W, a, b, th, up, down, use in ((EV, 2, 8, 1024, "up", "down", s.main), (s.EW[l], 9, MT, 512, "upm", "downm", s.big)):
                s.L.g_use(use); add(up, (W, ES, XE, ZE, P), th * 16, 0, 16, 1, v < 47, a, b); s.L.g_use(s.main); add("act", (ZE, ZI), 8 * 16, 1, 16, lo=a, hi=b); s.L.g_use(use); add(down, (W, ES, ZI, YE, P), th * 16, 0, 16, lo=a, hi=b); s.L.g_use(s.main)''',
   '''            s.L.g_use(s.big); add("upm", (s.EW[l], ES, XE, ZE, P), 512 * 16, 0, 16, 1, v < 47, 9); s.L.g_use(s.main); add("act", (ZE, ZI), 8 * 16, 1, 16, lo=9); s.L.g_use(s.big); add("downm", (s.EW[l], ES, ZI, YE, P), 512 * 16, 0, 16, lo=9); s.L.g_use(s.main)''')
