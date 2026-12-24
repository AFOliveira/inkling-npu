# experts for a single token: kernels of their own, without the cases for more tokens, with M blocks of weights asked for at once (4 messages each)
NEW = r'''
// The same for a single token, which is most of the time when guessing does not pay: small code without the other cases, and more reads in flight: 5-10% faster
#define ONE(counter, per, base) int c = claim(P + counter), e = c / (per); if (e >= 8) { if (z == 0x12345678) P[399] = 1; return; } TOUCH(counter, per, base) \
  int id = P[8 + 3 * e], pr = P[400 + P[9 + 3 * e]]; global const uchar *W = EW + (long)id * EXPERT + base + c % (per) * PIECE;
#define TOUCH(counter, per, base) if (!L && c + 64 < 8 * (per)) z ^= *(global const uint *)(EW + (long)P[8 + 3 * ((c + 64) / (per))] * EXPERT + base + (c + 64) % (per) * PIECE);
SG kernel void up1(global const uchar *EW, global const half *ES, global const half *XE, global half *ZE, global int *P) {
  uint z = 0; LOOP for (;;) { ONE(1, I / 2, 0) int r = c % (I / 2) * 2; float a[4] = {0, 0, 0, 0};
    LOOP for (int m = 0; m < 9; m += AT) { uchar8 w[AT * 4]; for (int i = 0; i < AT * 4; i++) w[i] = intel_sub_group_block_read_uc8(W + m * 512 + i * 128);
      INNER for (int b = 0; b < AT; b++) { global const half *y = XE + (m + b) * 256; half8 x[2] = {RH8(y), RH8(y + 128)}, ev = EVEN(x), od = ODD(x);
        for (int i = 0; i < 4; i++) { uchar8 u = w[b * 4 + i]; a[i] = MAD8(convert_half8(as_char8(u << (uchar8)4)), ev, MAD8(convert_half8(as_char8(u & (uchar8)0xF0)), od, a[i])); } } }
    global const half *sc = ES + id * 2 * H + r; float4 s = (float4)(sub_group_reduce_add(a[0]), sub_group_reduce_add(a[1]), sub_group_reduce_add(a[2]), sub_group_reduce_add(a[3])) * convert_float4((half4)(sc[0], sc[1], sc[I], sc[I + 1])); float2 ga = s.lo, up = s.hi;
    float2 v = (float2)(th(ga.x * .25f), th(ga.y * .25f)) * 4 / (1 + native_exp(-ga)) * (float2)(th(up.x * .04f), th(up.y * .04f)) * 25 / XS; if (!L) { global half *o = ZE + pr * I + (r & ~31) + ((r & 31) >> 1); o[0] = convert_half(v.x); o[16] = convert_half(v.y); } }
}
SG kernel void down1(global const uchar *EW, global const half *ES, global const half *ZE, global float *YE, global int *P) {
  uint z = 0; LOOP for (;;) { ONE(2, H / 8, 2654208) int r = c % (H / 8) * 8; float a[8]; for (int i = 0; i < 8; i++) a[i] = 0;
    LOOP for (int m = 0; m < 9; m += AT) { uchar8 w[AT * 4]; for (int i = 0; i < AT * 4; i++) w[i] = intel_sub_group_block_read_uc8(W + m * 512 + i * 128);
      INNER for (int b = 0; b < AT; b++) { half8 y = RH8(ZE + pr * I + (m + b) * 128), x = (half8)(y.s0246, y.s1357);
        for (int i = 0; i < 4; i++) { uchar8 u = w[b * 4 + i]; half8 lo = convert_half8(as_char8(u << (uchar8)4)), hi = convert_half8(as_char8(u & (uchar8)0xF0)); a[2 * i] += convert_float(hsum8((half8)(lo.lo, hi.lo) * x)); a[2 * i + 1] += convert_float(hsum8((half8)(lo.hi, hi.hi) * x)); } } }
    float8 s = 0; for (int i = 0; i < 8; i++) s[i] = sub_group_reduce_add(a[i]); s *= convert_float8(vload8(0, ES + id * 2 * H + H + r)); if (!L) vstore8(s, 0, YE + pr * H + r); }
}
'''
NEW = NEW.replace("INNER ", "LOOP " if ROLL else "")
if not TOUCH: NEW = NEW.replace(" TOUCH(counter, per, base) \\", " \\")
c = F["gpu.cl"]; i = c.index("// weighted sum of each token's experts"); F["gpu.cl"] = c[:i] + NEW.lstrip("\n") + c[i:]; opts(f"-DAT={M}")
py("for W, a, b in ((EV, 1, 8), (s.EW[l], 9, MT)):", 'add("up1", (EV, ES, XE, ZE, P), 1024 * 16, 0, 16, 1, v < 47, 1, 1); add("down1", (EV, ES, ZE, YE, P), 1024 * 16, 0, 16, 1, 0, 1, 1)\n            for W, a, b in ((EV, 2, 8), (s.EW[l], 9, MT)):')
