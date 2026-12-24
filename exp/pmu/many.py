# experts for more than 8 tokens: Q pairs per pass with the decoded weights kept in registers (256 per thread, so half as many threads)
NEW = r'''
#define UPM(N) { float a[4][N]; int pr[N]; for (int j = 0; j < N; j++) { pr[j] = P[400 + q[1] + k + min(j, q[2] - k - 1)]; for (int i = 0; i < 4; i++) a[i][j] = 0; } \
  LOOP for (int c = 0; c < 9; c++) { half8 lo[4], hi[4]; { uchar8 w[4]; for (int i = 0; i < 4; i++) w[i] = intel_sub_group_block_read_uc8(W + c * 512 + i * 128); for (int i = 0; i < 4; i++) { lo[i] = convert_half8(as_char8(w[i] << (uchar8)4)); hi[i] = convert_half8(as_char8(w[i] & (uchar8)0xF0)); } } \
    for (int g = 0; g < N; g += XN) { half8 ev[XN], od[XN]; for (int j = 0; j < XN; j++) { global const half *z = XE + (pr[g + j] >> 3) * H + c * 256; half8 x[2] = {RH8(z), RH8(z + 128)}; ev[j] = EVEN(x); od[j] = ODD(x); } \
      for (int j = 0; j < XN; j++) for (int i = 0; i < 4; i++) a[i][g + j] = MAD8(lo[i], ev[j], MAD8(hi[i], od[j], a[i][g + j])); } } \
  for (int i = 0; i < 2; i++) for (int j = 0; j < N; j++) { float ga = sub_group_reduce_add(a[i][j]) * convert_float(sc[r + i]), up = sub_group_reduce_add(a[2 + i][j]) * convert_float(sc[r + i + I]); int c = r + i; \
    if (!L) ZE[pr[j] * I + (c & ~31) + ((c & 31) >> 1) + (c & 1) * 16] = convert_half(th(ga * .25f) * 4 / (1 + native_exp(-ga)) * th(up * .04f) * 25 / XS); } }
SG kernel void upm(global const uchar *EW, global const half *ES, global const half *XE, global half *ZE, global int *P) {
  int ne = P[0]; for (;;) { NEXT(1, I / 2, 0) int r = at * 2; global const half *sc = ES + q[0] * 2 * H;
    for (int k = 0; k < q[2]; k += QN) if (q[2] - k <= XN) UPM(XN) else UPM(QN) }
}
#define DOWNM(N) { float a[8][N]; int pr[N]; for (int j = 0; j < N; j++) { pr[j] = P[400 + q[1] + k + min(j, q[2] - k - 1)]; for (int i = 0; i < 8; i++) a[i][j] = 0; } \
  LOOP for (int c = 0; c < 9; c++) { half8 w8[8]; { uchar8 v[4]; for (int i = 0; i < 4; i++) v[i] = intel_sub_group_block_read_uc8(W + c * 512 + i * 128); for (int i = 0; i < 8; i++) { uchar4 u = i & 1 ? v[i >> 1].hi : v[i >> 1].lo; w8[i] = (half8)(convert_half4(as_char4(u << (uchar4)4)), convert_half4(as_char4(u & (uchar4)0xF0))); } } \
    half8 y[N]; for (int j = 0; j < N; j++) { half8 x = RH8(ZE + pr[j] * I + c * 128); y[j] = (half8)(x.s0246, x.s1357); } for (int j = 0; j < N; j++) for (int i = 0; i < 8; i++) a[i][j] += convert_float(hsum8(w8[i] * y[j])); } \
  for (int i = 0; i < 8; i++) for (int j = 0; j < N; j++) { float v = sub_group_reduce_add(a[i][j]) * convert_float(sc[r + i]); if (!L) YE[pr[j] * H + r + i] = v; } }
SG kernel void downm(global const uchar *EW, global const half *ES, global const half *ZE, global float *YE, global int *P) {
  int ne = P[0]; for (;;) { NEXT(2, H / 8, 2654208) int r = at * 8; global const half *sc = ES + q[0] * 2 * H + H;
    for (int k = 0; k < q[2]; k += QD) if (q[2] - k <= XN) DOWNM(XN) else DOWNM(QD) }
}
'''
c = F["gpu.cl"]; i = c.index("// The same for a single token, which is most"); F["gpu.cl"] = c[:i] + NEW.lstrip("\n") + c[i:]; opts(f"-DQN={QN} -DXN={XN} -DQD={QD}" + (" -cl-intel-256-GRF-per-thread" if GRF else ""))
