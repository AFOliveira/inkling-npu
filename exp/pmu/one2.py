# single-token expert kernels, second round. AHEAD: ask for the next block of weights before computing this one. FUSE: `down` pieces follow in the same kernel, each expert's as soon as its `up` pieces are done
RD = "RW(%s, W + (m + 1) * 512)"
NEW = r'''
// The same for a single token, which is most of the time when guessing does not pay: small code without the other cases
#define TOUCH1(p) if (!L) z ^= *(global const uint *)(p);
#define RW(w, p) { global const uchar *p_ = p; w##0 = intel_sub_group_block_read_uc8(p_); w##1 = intel_sub_group_block_read_uc8(p_ + 128); w##2 = intel_sub_group_block_read_uc8(p_ + 256); w##3 = intel_sub_group_block_read_uc8(p_ + 384); }
#define LOW(u) convert_half8(as_char8((u) << (uchar8)4))
#define HIGH(u) convert_half8(as_char8((u) & (uchar8)0xF0))
#if AHEAD
#define WEIGHTS uchar8 w0, w1, w2, w3, n0, n1, n2, n3; RW(n, W)
#define NEXTW w0 = n0; w1 = n1; w2 = n2; w3 = n3; if (m < 8) RW(n, W + m * 512 + 512)
#else
#define WEIGHTS uchar8 w0, w1, w2, w3;
#define NEXTW RW(w, W + m * 512)
#endif
#define UP1 { int r = c % (I / 2) * 2; float a0 = 0, a1 = 0, a2 = 0, a3 = 0; WEIGHTS \
    LOOP for (int m = 0; m < 9; m++) { NEXTW global const half *y = XE + m * 256; half8 x[2] = {RH8(y), RH8(y + 128)}, ev = EVEN(x), od = ODD(x); \
      a0 = MAD8(LOW(w0), ev, MAD8(HIGH(w0), od, a0)); a1 = MAD8(LOW(w1), ev, MAD8(HIGH(w1), od, a1)); a2 = MAD8(LOW(w2), ev, MAD8(HIGH(w2), od, a2)); a3 = MAD8(LOW(w3), ev, MAD8(HIGH(w3), od, a3)); } \
    global const half *sc = ES + id * 2 * H + r; float4 s = (float4)(sub_group_reduce_add(a0), sub_group_reduce_add(a1), sub_group_reduce_add(a2), sub_group_reduce_add(a3)) * convert_float4((half4)(sc[0], sc[1], sc[I], sc[I + 1])); float2 ga = s.lo, up = s.hi; \
    float2 v = (float2)(th(ga.x * .25f), th(ga.y * .25f)) * 4 / (1 + native_exp(-ga)) * (float2)(th(up.x * .04f), th(up.y * .04f)) * 25 / XS; if (!L) { global half *o = ZE + pr * I + (r & ~31) + ((r & 31) >> 1); o[0] = convert_half(v.x); o[16] = convert_half(v.y); } }
#define D2(w, i) { half8 lo = LOW(w), hi = HIGH(w); a[2 * i] += convert_float(hsum8((half8)(lo.lo, hi.lo) * x)); a[2 * i + 1] += convert_float(hsum8((half8)(lo.hi, hi.hi) * x)); }
#define DOWN1 { int r = c % (H / 8) * 8; float a[8] = {0, 0, 0, 0, 0, 0, 0, 0}; WEIGHTS \
    LOOP for (int m = 0; m < 9; m++) { NEXTW half8 y = RH8(ZE + pr * I + m * 128), x = (half8)(y.s0246, y.s1357); D2(w0, 0) D2(w1, 1) D2(w2, 2) D2(w3, 3) } \
    float8 s = 0; for (int i = 0; i < 8; i++) s[i] = sub_group_reduce_add(a[i]); s *= convert_float8(vload8(0, ES + id * 2 * H + H + r)); if (!L) vstore8(s, 0, YE + pr * H + r); }
#define END1(n) if (c >= n) { if (z == 0x12345678) P[399] = 1; return; }
#define PIECE1(per, base) int e = c / (per), id = P[8 + 3 * e], pr = P[400 + P[9 + 3 * e]]; global const uchar *W = EW + (long)id * EXPERT + base + c % (per) * PIECE; if (c + 64 < 8 * (per)) TOUCH1(EW + (long)P[8 + 3 * ((c + 64) / (per))] * EXPERT + base + (c + 64) % (per) * PIECE)
SG kernel void up1(global const uchar *EW, global const half *ES, global const half *XE, global half *ZE, global int *P) {
  uint z = 0; LOOP for (;;) { int c = claim(P + 1); END1(4 * I) PIECE1(I / 2, 0) UP1 }
}
SG kernel void down1(global const uchar *EW, global const half *ES, global const half *ZE, global float *YE, global int *P) {
  uint z = 0; LOOP for (;;) { int c = claim(P + 2); END1(H) PIECE1(H / 8, 2654208) DOWN1 }
}
// both in one: a thread goes on with `down` while others finish `up`. DONE counts an expert's finished `up` pieces
#define DONE ((global atomic_int *)P + 64)
SG kernel void both1(global const uchar *EW, global const half *ES, global const half *XE, global half *ZE, global float *YE, global int *P) {
  uint z = 0; LOOP for (;;) { int c = claim(P + 1); if (c >= 4 * I) { c -= 4 * I; LOOP for (;;) { END1(H) PIECE1(H / 8, 2654208)
        int d; do { d = 0; if (!L) d = atomic_load_explicit(DONE + e, memory_order_acquire, memory_scope_device); d = sub_group_broadcast(d, 0); } while (d < I / 2); atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
        DOWN1 c = claim(P + 1) - 4 * I; } }
    PIECE1(I / 2, 0) UP1 atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device); if (!L) atomic_fetch_add_explicit(DONE + e, 1, memory_order_release, memory_scope_device); }
}
'''
if not TOUCH: NEW = NEW.replace("; if (c + 64 < 8 * (per)) TOUCH1(EW + (long)P[8 + 3 * ((c + 64) / (per))] * EXPERT + base + (c + 64) % (per) * PIECE)", ";")
c = F["gpu.cl"]; i = c.index("// weighted sum of each token's experts"); F["gpu.cl"] = c[:i] + NEW.lstrip("\n") + c[i:]; opts(f"-DAHEAD={AHEAD}")
RUN = 'add("both1", (EV, ES, XE, ZE, YE, P), 1024 * 16, 0, 16, 1, v < 47, 1, 1)' if FUSE else 'add("up1", (EV, ES, XE, ZE, P), 1024 * 16, 0, 16, 1, v < 47, 1, 1); add("down1", (EV, ES, ZE, YE, P), 1024 * 16, 0, 16, 1, 0, 1, 1)'
py("for W, a, b in ((EV, 1, 8), (s.EW[l], 9, MT)):", RUN + "\n            for W, a, b in ((EV, 2, 8), (s.EW[l], 9, MT)):")
