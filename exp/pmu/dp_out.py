# out4 with 8-bit inputs: O [t][8 key heads][384 bytes + 16 scales]
cl("#define XEROW 2368\n", "#define XEROW 2368\n#define XOROW 3584\n")
# attention: the end of a key head's work group writes bytes; S has room behind the partial sums
i = F["gpu.cl"].index("  for (int c = s; c < 24; c += NS) {"); j = F["gpu.cl"].index("\n}", i)
F["gpu.cl"] = F["gpu.cl"][:i] + r'''  local float *V = S + NS * 400; float m = 1e-9f; float v_[24 / NS + 1]; for (int c = s, n = 0; c < 24; c += NS, n++) { float v = 0; for (int k = 0; k < 8; k++) v += NS == 8 ? S[k * 400 + c * 16 + l] : S[k * 400 + c * 16 + l] + S[k * 400 + 3200 + c * 16 + l]; int d = (g * 3 + c / 8) * 128 + (c & 7) * 16 + l; v *= tot[c / 8] / (1 + exp(-Y[t * ROWS + R_G + d])); v_[n] = v; m = fmax(m, fabs(v)); } \
  V[s * 16 + l] = m; barrier(CLK_LOCAL_MEM_FENCE); m = 1e-9f; for (int k = 0; k < NS; k++) m = fmax(m, V[k * 16 + l]); m /= 127; global char *o8 = O + t * XOROW + g * 448; if (!s) ((global float *)(o8 + 384))[l] = m; \
  for (int c = s, n = 0; c < 24; c += NS, n++) o8[(c >> 2) * 64 + l * 4 + (c & 3)] = convert_char(rint(v_[n] / m)); \
}''' + F["gpu.cl"][j + 2:]
F["gpu.cl"] = F["gpu.cl"].replace("global const float *Y, global half *O, global const int *U, int full, int cap, local float *S)", "global const float *Y, global char *O, global const int *U, int full, int cap, local float *S)")
F["gpu.py"] = F["gpu.py"].replace("loc(n * 400)), n * 16, 8", "loc(n * 416)), n * 16, 8").replace("XI = D(3, MT, 2496, t=np.int8);", "XI = D(3, MT, 2496, t=np.int8); O = D(MT, 3584, t=np.int8);").replace("X, Y, SK, Q, B, O, AY,", "X, Y, SK, Q, B, AY,").replace("D(MT, 24, 1056), D(MT, 3072, t=h2), D(MT, H)", "D(MT, 24, 1056), D(MT, H)")
# the kernel
c = F["gpu.cl"]; i = c.index("// output rows: 3072 columns"); j = c.index("// output layer\n", i); c = c[:i] + c[j:]
new = r'''// output rows: 3072 columns, the 8 key heads' 384 one after another: a scale of the weights covers two heads (3 blocks), one of the inputs one head
#define OUT4 int row = g * 4; global const uchar *W = W0 + 10702848 + (long)g * 6656; global const half *sc = (global const half *)(W + 6144);
#define XO(j, q) RU2(X + (t + j) * XOROW + (q) * 64 + (q) / 6 * 64)
// quarter q (64 bytes of inputs) belongs to: block q / 4, low nibbles for q % 4 < 2, 32-bit words 16 (q % 2)..
#define PAIRQ(R, N, q, w) { uint2 x[N]; for (int j = 0; j < N; j++) x[j] = XO(j, q); for (int j = 0; j < N; j++) { for (int i = 0; i < R; i++) DOT(a[i][j], w[i].s0, x[j].s0) for (int i = 0; i < R; i++) DOT(a[i][j], w[i].s1, x[j].s1) } }
#define FLUSH(R, N, e) for (int j = 0; j < N; j++) { float y = RF1(X + (t + j) * XOROW + (m * 2 + e) * 448 + 384); for (int i = 0; i < R; i++) f[i][j] += convert_float(a[i][j]) * (z[i] * y); }
#define BLOCK(R, c) for (int i = 0; i < R; i++) u[i] = RU2(W + (m * 3 + c) * 512 + (h_ + i) * 128); UNPACK(R)
#define OUT8(N, R, h) { const int h_ = h; float f[R][N]; for (int i = 0; i < R; i++) for (int j = 0; j < N; j++) f[i][j] = 0; \
  LOOP for (int m = 0; m < 4; m++) { int a[R][N]; uint2 u[R], w[R]; float z[R]; for (int i = 0; i < R; i++) z[i] = convert_float(RH1(sc + (h + i) * 64 + m * 16)) / 16; ZERO(R, N) \
    BLOCK(R, 0) PAIRQ(R, N, m * 12, w) PAIRQ(R, N, m * 12 + 2, u) BLOCK(R, 1) PAIRQ(R, N, m * 12 + 4, w) FLUSH(R, N, 0) ZERO(R, N) PAIRQ(R, N, m * 12 + 6, u) BLOCK(R, 2) PAIRQ(R, N, m * 12 + 8, w) PAIRQ(R, N, m * 12 + 10, u) FLUSH(R, N, 1) } \
  for (int j = 0; j < N; j++) for (int i = 0; i < R; i++) { float v = sub_group_reduce_add(f[i][j]); if (!L) Y[(t + j) * H + row + h + i] = v; } }
#define OUT4A global const uchar *W0, global const char *X, global float *Y, global const int *U
#ifdef BIG
SG kernel void out4m(OUT4A) { MANY OUT4 if (left <= 4) OUT8(4, 4, 0) else OUT8(8, 4, 0) }
#else
SG kernel void out4_1(OUT4A) { int g = get_group_id(0), t = 0; OUT4 OUT8(1, 4, 0) }
SG kernel void out4_2(OUT4A) { int g = get_group_id(0), t = 0; OUT4 OUT8(2, 4, 0) }
SG kernel void out4_3(OUT4A) { int g = get_group_id(0), t = 0; OUT4 OUT8(3, 4, 0) }
SG kernel void out4_4(OUT4A) { int g = get_group_id(0), t = 0; OUT4 OUT8(4, 4, 0) }
SG kernel void out4_6(OUT4A) { int g = get_group_id(0), t = 0; OUT4 OUT8(6, 2, 0) OUT8(6, 2, 2) }
SG kernel void out4_8(OUT4A) { int g = get_group_id(0), t = 0; OUT4 OUT8(8, 2, 0) OUT8(8, 2, 2) }
#endif
'''
i = c.index("SG kernel void rows4_8("); i = c.index("#endif\n", i) + 7; F["gpu.cl"] = c[:i] + new + c[i:]
py('each("out4", (AW, O, AY, U), H // 4 * 16, 1, 16, 8)', 'each("out4", (AW, O, AY, U), H // 4 * 16, 1, 16, 8, most=8); s.L.g_use(s.big); add("out4m", (AW, O, AY, U), H // 4 * 16, 1, 16, 8, lo=9); s.L.g_use(s.main)')
py("class GpuEngine(R.Engine):\n", '''class GpuEngine(R.Engine):
    def prepare(s):
        b = np.fromfile("models/i4cw/int4.bin", np.uint8, 24 * AZ); s.AW = [s.buf((AZ,), np.uint8, False) for _ in range(24)]
        for l in range(24):
            x = b[l * AZ + AO:(l + 1) * AZ].reshape(576, 6656)[:, :6144]; w = x.reshape(576, 48, 4, 16, 2); q = np.stack([w[..., 0] & 15, w[..., 0] >> 4, w[..., 1] & 15, w[..., 1] >> 4], 2).reshape(576, 48, 2, 2, 4, 16)
            x[:] = (q[:, :, 0] | q[:, :, 1] << 4).transpose(0, 1, 2, 4, 3).reshape(576, 6144)
        s.fill([(b, l * AZ, AZ, s.AW[l]) for l in range(24)])
''')
