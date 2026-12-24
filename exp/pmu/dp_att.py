# rows4 with 8-bit inputs. New order of the INT4 rows for that: 32-bit word v * 16 + l of a block's 128 bytes holds, in byte b, columns (v * 4 + b) * 16 + l (low nibble) and 128 + that (high)
cl("// For the router as they are", '''// X (fp16, for rows16) and the same as 8-bit integers for rows4 at XI: word v * 16 + l of 128 columns has columns (v * 4 + b) * 16 + l; behind the row a scale per 48 columns, as the weights have
#define XIROW 2496
inline void rows_input(local float *S, global half *X, global char *XI, int s, float8 x) {
  int l = L, m = s / 6; WH8(X + s * 128, convert_half8(x)); float8 y = fabs(x); float4 z = fmax(y.lo, y.hi); z.lo = fmax(z.lo, z.hi); intel_sub_group_block_write((local uint *)(S + s * 16), as_uint(fmax(z.s0, z.s1))); barrier(CLK_LOCAL_MEM_FENCE);
  float b = 1e-9f; for (int k = 0; k < 6; k++) b = fmax(b, as_float(intel_sub_group_block_read((local const uint *)(S + (m * 6 + k) * 16)))); b /= 127; if (s % 6 == 0) intel_sub_group_block_write((global uint *)(XI + H + m * 64), as_uint(b));
  x = rint(x / b); intel_sub_group_block_write2((global uint *)(XI + s * 128), (uint2)(as_uint(convert_char4(x.lo)), as_uint(convert_char4(x.hi))));
}
// For the router as they are''')
cl("WH8(X + (i * MT + t) * H + s * 128, convert_half8(x * inv(a[0]) / XS * RF8(FB + IN_NORM + (full ? i : 0) * H + s * 128)));", "rows_input(S, X + (i * MT + t) * H, XI + (i * MT + t) * XIROW, s, x * inv(a[0]) / XS * RF8(FB + IN_NORM + (full ? i : 0) * H + s * 128));")
cl("else WH8(X + (i * MT + t) * H + s * 128, convert_half8(x / XS));", "else rows_input(S, X + (i * MT + t) * H, XI + (i * MT + t) * XIROW, s, x / XS);")
import re
c = F["gpu.cl"]
for k in ("pre", "gate_norm"): i = c.index("SG kernel void " + k + "("); j = c.index("global half *X,", i); assert j - i < 400, k; c = c[:j] + "global char *XI, " + c[j:]
# rows4
i = c.index("SG kernel void rows4("); j = c.index("BATCHES(ROWS4N, )\n", i) + len("BATCHES(ROWS4N, )\n")
c = c[:i] + r'''#define IN4 int row = g * 4; global const uchar *W = W0 + (long)g * 4992; global const half *sc = (global const half *)(W + 4 * I); global const char *x0 = X + (multi && row >= R_K ? (row >= R_V ? 2 : 1) * MT * XIROW : 0);
// Y [t][ROWS] = X W' for R of the 4 rows and N tokens: integer sums over the 48 columns of a scale, then fp32. FA: tokens whose inputs are requested at once
#define XR(j) intel_sub_group_block_read4((global const uint *)(x0 + (t + j) * XIROW + c * 256))
#define ADDT(R, A, B) { uint4 x[B - A]; for (int j = A; j < B; j++) x[j - A] = XR(j); for (int j = A; j < B; j++) { for (int r = 0; r < R; r++) DOT(a[r][j], w[r].s0, x[j - A].s0) for (int r = 0; r < R; r++) DOT(a[r][j], w[r].s1, x[j - A].s1) for (int r = 0; r < R; r++) DOT(a[r][j], u[r].s0, x[j - A].s2) for (int r = 0; r < R; r++) DOT(a[r][j], u[r].s1, x[j - A].s3) } }
#define ROWS8(N, R, h, TOKENS) { float f[R][N]; for (int r = 0; r < R; r++) for (int j = 0; j < N; j++) f[r][j] = 0; \
  LOOP for (int m = 0; m < 3; m++) { int a[R][N]; for (int r = 0; r < R; r++) for (int j = 0; j < N; j++) a[r][j] = 0; \
    LOOP for (int c = m * 3; c < m * 3 + 3; c++) { uint2 u[R], w[R]; for (int r = 0; r < R; r++) u[r] = intel_sub_group_block_read2((global const uint *)(W + c * 512 + (h + r) * 128)); for (int r = 0; r < R; r++) { w[r] = u[r] << 4 & 0xF0F0F0F0; u[r] &= 0xF0F0F0F0; } TOKENS } \
    float z[R]; for (int r = 0; r < R; r++) z[r] = convert_float(RH1(sc + (h + r) * 48 + m * 16)) / 16; for (int j = 0; j < N; j++) { float y = as_float(intel_sub_group_block_read((global const uint *)(x0 + (t + j) * XIROW + H + m * 64))); for (int r = 0; r < R; r++) f[r][j] += convert_float(a[r][j]) * (z[r] * y); } } \
  for (int j = 0; j < N; j++) for (int r = 0; r < R; r++) { float v = sub_group_reduce_add(f[r][j]); if (!L) Y[(t + j) * ROWS + row + h + r] = v; } }
#define ROWS4A global const uchar *W0, global const char *X, global float *Y, global const int *U, int multi
SG kernel void rows4_1(ROWS4A) { int g = get_group_id(0), t = 0; IN4 ROWS8(1, 4, 0, ADDT(4, 0, 1)) }
SG kernel void rows4_2(ROWS4A) { int g = get_group_id(0), t = 0; IN4 ROWS8(2, 4, 0, ADDT(4, 0, 2)) }
SG kernel void rows4_3(ROWS4A) { int g = get_group_id(0), t = 0; IN4 ROWS8(3, 4, 0, ADDT(4, 0, 2) ADDT(4, 2, 3)) }
SG kernel void rows4_4(ROWS4A) { int g = get_group_id(0), t = 0; IN4 ROWS8(4, 4, 0, ADDT(4, 0, 2) ADDT(4, 2, 4)) }
SG kernel void rows4_6(ROWS4A) { int g = get_group_id(0), t = 0; IN4 ROWS8(6, 2, 0, ADDT(2, 0, 3) ADDT(2, 3, 6)) ROWS8(6, 2, 2, ADDT(2, 0, 3) ADDT(2, 3, 6)) }
SG kernel void rows4_8(ROWS4A) { int g = get_group_id(0), t = 0; IN4 ROWS8(8, 2, 0, ADDT(2, 0, 4) ADDT(2, 4, 8)) ROWS8(8, 2, 2, ADDT(2, 0, 4) ADDT(2, 4, 8)) }
#ifdef BIG
SG kernel void rows4m(ROWS4A) { MANY IN4 if (left <= 4) ROWS8(4, 4, 0, ADDT(4, 0, 4)) else ROWS8(8, 4, 0, ADDT(4, 0, 4) ADDT(4, 4, 8)) }
#endif
''' + c[j:]
# DOT is defined with `up`, further down: move it up; tokens past the batch: write into the rows of tokens that are not there (buffers hold MT tokens, batches are filled up to 8)
d = c[c.index("int __builtin_IB_dp4a_ss"):]; d = d[:d.index("\n", d.index("#define DOT")) + 1]; c = c.replace(d, "", 1); i = c.index("#define IN4 int row"); c = c[:i] + d + c[i:]; F["gpu.cl"] = c
py("X, Y, SK, Q, B, O, AY, PART, XE, ZE, YE, P, GX, GS, GZ, RO = ", "XI = D(3, MT, 2496, t=np.int8); X, Y, SK, Q, B, O, AY, PART, XE, ZE, YE, P, GX, GS, GZ, RO = ")
py('add("gate_norm", (FB, GX, X,', 'add("gate_norm", (FB, GX, XI, X,'); py('add("pre", (HN, FB, X,', 'add("pre", (HN, FB, XI, X,')
py('each("rows4", (AW, X, Y, U, i(multi)), 2144 * 16, 1, 16, 8, 1)', 'each("rows4", (AW, XI, Y, U, i(multi)), 2144 * 16, 1, 16, 8, 1, most=8); s.L.g_use(s.big); add("rows4m", (AW, XI, Y, U, i(multi)), 2144 * 16, 1, 16, 8, 1, lo=9); s.L.g_use(s.main)')
py("class GpuEngine(R.Engine):\n", '''class GpuEngine(R.Engine):
    def prepare(s):
        b = np.fromfile("models/i4cw/int4.bin", np.uint8, 24 * AZ); s.AW = [s.buf((AZ,), np.uint8, False) for _ in range(24)]
        for l in range(24):
            x = b[l * AZ:l * AZ + AO].reshape(2144, 4992)[:, :4608]; w = x.reshape(2144, 36, 4, 16, 2); q = np.stack([w[..., 0] & 15, w[..., 0] >> 4, w[..., 1] & 15, w[..., 1] >> 4], 2).reshape(2144, 36, 2, 2, 4, 16)      # [half][v][byte][lane]
            x[:] = (q[:, :, 0] | q[:, :, 1] << 4).transpose(0, 1, 2, 4, 3).reshape(2144, 4608)
        s.fill([(b, l * AZ, AZ, s.AW[l]) for l in range(24)])
''')
