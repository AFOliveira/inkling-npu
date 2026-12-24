# the new core for the attention matrices and the output layer: 4 rows and up to 8 tokens per pass; many tokens: threads next to each other take the same rows
import re; c = F["gpu.cl"]; i = c.index("#define MAD8(w, x, a)"); j = c.index("// fp16 rows: sink scores (24)", i)
py('import ', f'APART = {APART}\nimport ', 1) if F['gpu.py'].count('import ') == 1 else F.__setitem__('gpu.py', F['gpu.py'].replace('class GpuEngine(R.Engine):', f'APART = {APART}\nclass GpuEngine(R.Engine):', 1))
opts('-DWAT="W+r*(cols/2)+c/2"' if APART else '-DWAT="W+c*2+r*128"')
new = r'''// Y [t][step] = X W' for INT4 rows with a scale per 48 columns (lane l over 3 blocks of 256): per 4 rows blocks of 4 x 128 bytes, then 4 x cols / 48 scales.
#define NIBZ(w, z) (NIB(w) * (half4)(z))
#define ROWS4(N, CV) { half a[4][N]; for (int r = 0; r < 4; r++) for (int j = 0; j < N; j++) a[r][j] = 0; \
  LOOP for (int m = 0; m < cols / 768; m++) { half z[4]; for (int r = 0; r < 4; r++) z[r] = RH1(sc + r * (cols / 48) + m * 16); \
    LOOP for (int c = m * 768; c < m * 768 + 768; c += 256) { ushort4 u[4]; half8 lo[4], hi[4]; for (int r = 0; r < 4; r++) u[r] = RW4(WAT); \
      for (int r = 0; r < 4; r++) { lo[r] = (half8)(NIBZ(u[r] << (ushort4)6, z[r]), NIBZ(u[r] << (ushort4)2, z[r])); hi[r] = (half8)(NIBZ(u[r] >> (ushort4)2, z[r]), NIBZ(u[r] >> (ushort4)6, z[r])); } \
      for (int j = 0; j < N; j++) { half8 x = RH8(x0 + (t + j) * cols + c), y = RH8(x0 + (t + j) * cols + c + 128); for (int r = 0; r < 4; r++) a[r][j] = chain(lo[r], x, a[r][j]); for (int r = 0; r < 4; r++) a[r][j] = chain(hi[r], y, a[r][j]); } } } \
  for (int j = 0; j < N; j++) for (int r = 0; r < 4; r++) { float v = TOTAL(a[r][j]); if (!L) Y[(t + j) * step + row + r] = CV(v); } }
#define BATCHES(f, CV) f(1, CV) f(2, CV) f(3, CV) f(4, CV) f(6, CV) f(8, CV)
#define MANY int n_ = get_num_groups(1), k_ = get_group_id(0) + get_group_id(1) * get_num_groups(0), g = k_ / n_, t = k_ % n_ * 8, left = U[0] - t;      /* threads next to each other: the same rows, other tokens */
#define CASES(CV) if (left == 1) ROWS4(1, CV) else if (left == 2) ROWS4(2, CV) else if (left <= 4) ROWS4(4, CV) else ROWS4(8, CV)
// query, gate, distance, key and value rows
#define IN4 const int cols = H, step = ROWS; int row = g * 4; global const uchar *W = W0 + (long)g * 4992; global const half *sc = (global const half *)(W + 4 * I), *x0 = X + (multi && row >= R_K ? (row >= R_V ? 2 : 1) * MT * H : 0);
SG kernel void rows4(global const uchar *W0, global const half *X, global float *Y, global const int *U, int multi) { MANY IN4 CASES() }
#define ROWS4N(N, CV) SG kernel void rows4_##N(global const uchar *W0, global const half *X, global float *Y, global const int *U, int multi) { int g = get_group_id(0), t = 0; IN4 ROWS4(N, CV) }
BATCHES(ROWS4N, )
// output rows: 3072 columns
#define OUT4 const int cols = 3072, step = H; int row = g * 4; global const uchar *W = W0 + 10702848 + (long)g * 6656; global const half *sc = (global const half *)(W + 6144), *x0 = X;
SG kernel void out4(global const uchar *W0, global const half *X, global float *Y, global const int *U) { MANY OUT4 CASES() }
#define OUT4N(N, CV) SG kernel void out4_##N(global const uchar *W0, global const half *X, global float *Y, global const int *U) { int g = get_group_id(0), t = 0; OUT4 ROWS4(N, CV) }
BATCHES(OUT4N, )
// output layer
#define LOG4 const int cols = H, step = NVR; int row = g * 4; global const uchar *W = W0 + (long)g * 4992; global const half *sc = (global const half *)(W + 4 * I), *x0 = X + U[3] * H;
#define LOG4N(N, CV) SG kernel void log4_##N(global const uchar *W0, global const half *X, global half *Y, global const int *U) { int g = get_group_id(0), t = 0; LOG4 ROWS4(N, CV) }
BATCHES(LOG4N, convert_half)
'''
F["gpu.cl"] = c[:i] + new + c[j:]
py("class GpuEngine(R.Engine):\n", '''class GpuEngine(R.Engine):
    def prepare(s):
        b = np.fromfile("models/i4cw/int4.bin", np.uint8); L_ = R.LIB; L_.int4_reorder.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_long, ctypes.c_int]; at = b.ctypes.data
        for l in range(24): L_.int4_reorder(at + l * AZ, 2144, H, APART); L_.int4_reorder(at + l * AZ + AO, 576, 3072, APART)
        L_.int4_reorder(at + 24 * AZ, 50015, H, APART); s.AW = [s.buf((AZ,), np.uint8, False) for _ in range(24)]; s.WU = s.buf((WZ,), np.uint8, False); s.fill([(b, l * AZ, AZ, s.AW[l]) for l in range(24)] + [(b, 24 * AZ, WZ, s.WU)])
''')
