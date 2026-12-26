# (after p1_tail) full passes of upm and downm ask for the inputs of the next half step while they calculate this one
cl('''#define UPM(N, N0, MORE) {''', '''// N = 8: what the next half step needs is on its way while this one is calculated. d: the step after c (past the end: the last again)
#define HALF(R, X, w0, w1, x) ALL(j, 8) { ALL(i, R) DOT(a[i][j], X[i].w0, x[j].s0) ALL(i, R) DOT(a[i][j], X[i].w1, x[j].s1) }
#define AHEAD { uint2 u[4], x[8], y[8]; ALL(i, 4) u[i] = RU2(W + i * 128); ALL(j, 8) x[j] = RU2(XE + AT(xo, 2 * j)); \\
  LOOP for (int c = 0; c < 9; c++) { int d = min(c + 1, 8); uint2 lo[4], hi[4]; ALL(j, 8) y[j] = RU2(XE + AT(xo, 2 * j) + c * 256 + 128); ALL(i, 4) { lo[i] = u[i] << 4 & 0xF0F0F0F0; hi[i] = u[i] & 0xF0F0F0F0; } ALL(i, 4) u[i] = RU2(W + d * 512 + i * 128); \\
    HALF(4, lo, s0, s1, x) ALL(j, 8) x[j] = RU2(XE + AT(xo, 2 * j) + d * 256); HALF(4, hi, s0, s1, y) } }
#define UPM(N, N0, MORE) {''')
cl("xo = (p >> 3) * XEROW; ZERO(4, N) TIMES(4, 0, 0, 9, XM, N0, MORE) float v[32]", "xo = (p >> 3) * XEROW; ZERO(4, N) MORE float v[32]")
cl("EACH(UPM(1, 1, ), UPM(2, 2, ), UPM(4, 4, ), UPM(8, 8, )) }", "EACH(UPM(1, 1, TIMES(4, 0, 0, 9, XM, 1, )), UPM(2, 2, TIMES(4, 0, 0, 9, XM, 2, )), UPM(4, 4, TIMES(4, 0, 0, 9, XM, 4, )), UPM(8, 8, AHEAD)) }")
