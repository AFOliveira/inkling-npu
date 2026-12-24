# INT4 also for the value rows (V), the attention output rows (O) and the output layer (U), a scale per 48 columns, from gptq.py
import re; c = F["gpu.cl"]
cl("x[j] = RH8(x0 + (t + o + j) * H + at);", "x[j] = RH8(x0 + (t + o + j) * cols + at);")
cl("LOOP for (int m = 0; m < 3; m++) { float z[RN]; for (int r = 0; r < RN; r++) z[r] = convert_float(RH1(sc + (p + r) * 48 + m * 16)); \\", "LOOP for (int m = 0; m < cols / 768; m++) { float z[RN]; for (int r = 0; r < RN; r++) z[r] = convert_float(RH1(sc + (p + r) * (cols / 48) + m * 16)); \\")
cl("u[r] = intel_sub_group_block_read_uc8(W + (p + r) * I + c / 2);", "u[r] = intel_sub_group_block_read_uc8(W + (p + r) * (cols / 2) + c / 2);")
cl("if (!L) Y[(t + j) * ROWS + row + p + r] = v; } }", "if (!L) Y[(t + j) * step + row + p + r] = CV(v); } }")
cl("#define ROWS4(N, RN, A, B, B2) LOOP", "#define ROWS4(N, RN, A, B, B2, CV) LOOP")
i = F["gpu.cl"].index("SG kernel void rows4(global const uchar *W0"); j = F["gpu.cl"].index("// fp16 rows: sink scores (24)", i)
new = r'''#define BATCHES(f, CV) f(1, 4, 1, , , CV) f(2, 4, 2, , , CV) f(3, 4, 3, , , CV) f(4, 4, 4, , , CV) f(6, 2, 3, { X4S(2, 3, 3, c) }, { X4S(2, 3, 3, c + 128) }, CV) f(8, 2, 4, { X4S(2, 4, 4, c) }, { X4S(2, 4, 4, c + 128) }, CV)
#define CASES(CV) switch (min(8, T - t)) { case 1: ROWS4(1, 4, 1, , , CV) break; case 2: ROWS4(2, 4, 2, , , CV) break; case 3: ROWS4(3, 4, 3, , , CV) break; case 4: ROWS4(4, 4, 4, , , CV) break; case 5: case 6: ROWS4(6, 2, 3, { X4S(2, 3, 3, c) }, { X4S(2, 3, 3, c + 128) }, CV) break; default: ROWS4(8, 2, 4, { X4S(2, 4, 4, c) }, { X4S(2, 4, 4, c + 128) }, CV) }
// query, gate, distance, key and value rows
#define IN4 const int cols = H, step = ROWS; int g = get_group_id(0), row = g * 4; global const uchar *W = W0 + (long)g * 4992; global const half *sc = (global const half *)(W + 4 * I), *x0 = X + (multi && row >= R_K ? (row >= R_V ? 2 : 1) * MT * H : 0);
SG kernel void rows4(global const uchar *W0, global const half *X, global float *Y, global const int *U, int multi) { IN4 int T = U[0], t = get_group_id(1) * 8; CASES() }
#define ROWS4N(N, RN, A, B, B2, CV) SG kernel void rows4_##N(global const uchar *W0, global const half *X, global float *Y, global const int *U, int multi) { IN4 int t = 0; ROWS4(N, RN, A, B, B2, CV) }
BATCHES(ROWS4N, )
// output rows: 3072 columns
#define OUT4 const int cols = 3072, step = H; int g = get_group_id(0), row = g * 4; global const uchar *W = W0 + (long)g * 6656; global const half *sc = (global const half *)(W + 6144), *x0 = X;
SG kernel void out4(global const uchar *W0, global const half *X, global float *Y, global const int *U) { OUT4 int T = U[0], t = get_group_id(1) * 8; CASES() }
#define OUT4N(N, RN, A, B, B2, CV) SG kernel void out4_##N(global const uchar *W0, global const half *X, global float *Y, global const int *U) { OUT4 int t = 0; ROWS4(N, RN, A, B, B2, CV) }
BATCHES(OUT4N, )
// output layer
#define LOG4 const int cols = H, step = NVR; int g = get_group_id(0), row = g * 4; global const uchar *W = W0 + (long)g * 4992; global const half *sc = (global const half *)(W + 4 * I), *x0 = X + U[3] * H;
#define LOG4N(N, RN, A, B, B2, CV) SG kernel void log4_##N(global const uchar *W0, global const half *X, global half *Y, global const int *U) { LOG4 int t = 0; ROWS4(N, RN, A, B, B2, CV) }
BATCHES(LOG4N, convert_half)
'''
F["gpu.cl"] = F["gpu.cl"][:i] + new + F["gpu.cl"][j:]; opts("-DNVR=200060")
