# upm, downm: the ends of a pass (sums over the lanes, scales, activations, stores) for all rows and pairs at once
cl('''#define EACH(k1, k2, k4, k8) for''', '''// The sums over the lanes of n = 16, 8 or 4 numbers at once, one per lane of the result (again and again if n < 16), added in the order of sub_group_reduce_add. One at a time, every instruction waits for the
// one before it, and so do the activations: that took longer than a pass's multiplications. Two vectors become one: the upper half of each is added to its lower half, then the upper quarters, ..
#define FOLD(k, lo, hi) for (int i = 0; i < max(1, n >> k); i++) { float c, a = v[2 * i], b = v[n >> (k - 1) > 1 ? 2 * i + 1 : 0]; __asm__("add (M1_NM, 8) %0(0,0)<1> %1(0,0)" lo " %1" hi "\\nadd (M1_NM, 8) %0(1,0)<1> %2(0,0)" lo " %2" hi : "=rw"(c) : "rw"(a), "rw"(b)); v[i] = c; }
inline float sums(float *v, int n) { FOLD(1, "<1;1,0>", "(1,0)<1;1,0>") FOLD(2, "<8;4,1>", "(0,4)<8;4,1>") FOLD(3, "<4;2,1>", "(0,2)<4;2,1>") FOLD(4, "<2;1,0>", "(0,1)<2;1,0>") return v[0]; }
#define AT(x, j) sub_group_broadcast(x, j)
// `up` for N pairs: lane 2 j + i is row i of pair j; the pairs and their inputs' places are one vector too
#define XM(j) RU4(XE + AT(xo, 2 * (j)) + c * 256)
#define UPM(N, N0, MORE) { int a[4][N], p = P[400 + q[1] + k + min((int)L >> 1, n - 1)], xo = (p >> 3) * XEROW; ZERO(4, N) TIMES(4, 0, 0, 9, XM, N0, MORE) float v[32], ga, up; \\
  ALL(j, N) { float z = RF1(XE + AT(xo, 2 * j) + H) / 16; ALL(i, 4) v[(i >> 1) * 2 * N + 2 * j + (i & 1)] = convert_float(a[i][j]) * z; } \\
  ga = sums(v, min(16, 4 * N)); if (N == 8) up = sums(v + 16, 16); else up = intel_sub_group_shuffle_down(ga, ga, 2 * N & 15); ga *= s1; up *= s2; if (N == 8 || L < 2 * N) ZE[p * I + ZAT(r) + (L & 1) * 64] = ACT(ga, up); }
#define EACH(k1, k2, k4, k8) for''')
cl("int r = at * 2; global const half *sc = ES + q[0] * 2 * H; EACH(UPN(1, 1, ), UPN(2, 2, ), UPN(4, 4, ), UPN(8, 8, )) }", "int r = at * 2; global const half *sc = ES + q[0] * 2 * H + r + (L & 1); float s1 = convert_float(sc[0]), s2 = convert_float(sc[I]); EACH(UPM(1, 1, ), UPM(2, 2, ), UPM(4, 4, ), UPM(8, 8, )) }")
cl('''#ifdef BIG
SG kernel void downm(''', '''#ifdef BIG
#define XDM(j) RU2(ZI + AT(zo, j) + c * 128)
#define ALSOM(R, A, B) { uint2 x[B - A]; for (int j = A; j < B; j++) x[j - A] = XDM(j); DOTD(R, A, B) }
#define DOWNM(N, N0, MORE) { int a[8][N], p = P[400 + q[1] + k + min((int)L & 7, n - 1)], zo = p * ZROW; ZERO(8, N) \\
  LOOP for (int c = 0; c < 9; c++) { uint2 u[4], w[4]; for (int i = 0; i < 4; i++) u[i] = RU2(W + c * 512 + i * 128); uint2 x[N0]; for (int j = 0; j < N0; j++) x[j] = XDM(j); UNPACK(4) DOTD(8, 0, N0) MORE } \\
  float v[8 * N]; ALL(j, N) { float z = RF1(ZI + AT(zo, j) + I); ALL(i, 8) v[j * 8 + i] = convert_float(a[i][j]) * z; } \\
  ALL(m, (N + 1) / 2) { float y = sums(v + m * 16, N == 1 ? 8 : 16) * s1; YE[(L < 8 || N == 1 ? AT(p, 2 * m) : AT(p, 2 * m + 1)) * H + r + (L & 7)] = y; } }
SG kernel void downm(''')
cl("int r = at * 8; global const half *sc = ES + q[0] * 2 * H + H; EACH(DOWNN(1, 8, 0, 1, ), DOWNN(2, 8, 0, 2, ), DOWNN(4, 8, 0, 4, ), DOWNN(8, 8, 0, 4, ALSOD(8, 4, 8))) }", "int r = at * 8; float s1 = convert_float(ES[q[0] * 2 * H + H + r + (L & 7)]); EACH(DOWNM(1, 1, ), DOWNM(2, 2, ), DOWNM(4, 4, ), DOWNM(8, 4, ALSOM(8, 4, 8))) }")
