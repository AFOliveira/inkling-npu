# takes parts out of `up` (results are wrong on purpose): which part keeps it from the pure reading speed?
a = "ev[j] = EVEN(x); od[j] = ODD(x); }"
if K == "noinput": cl("half8 x[2] = {RH8(z), RH8(z + 128)}; ev[j] = EVEN(x); od[j] = ODD(x); }", "half8 x[2] = {c + L, c - L}; ev[j] = EVEN(x); od[j] = ODD(x); }")
if K == "nomath": cl("for (int j = 0; j < N; j++) a[i][j] = MAD8(lo, ev[j], MAD8(hi, od[j], a[i][j])); } }", "for (int j = 0; j < N; j++) a[i][j] += convert_float(lo.s0 + lo.s1 + lo.s2 + lo.s3 + lo.s4 + lo.s5 + lo.s6 + lo.s7 + ev[j].s0 + od[j].s1 + hi.s0); } }")
if K == "nowrite": cl("if (!L) ZE[pr[j] * I", "if (!L && ga == 1234.5f) ZE[pr[j] * I")
if K == "nofetch": py("            if v < 47: fetch(0, 34, v + 1, 0)\n", ""); py('add("up", (W, ES, XE, ZE, P), 1024 * 16, 0, 16, 1, v < 47, a, b)', 'add("up", (W, ES, XE, ZE, P), 1024 * 16, 0, 16, 1, 0, a, b)')
if K == "noscale": cl("sub_group_reduce_add(a[i][j]) * convert_float(sc[r + i]), up = sub_group_reduce_add(a[2 + i][j]) * convert_float(sc[r + i + I])", "sub_group_reduce_add(a[i][j]), up = sub_group_reduce_add(a[2 + i][j])")
if K == "notouch": cl("if (!L && c + 64 < ne * (per)) z ^=", "if (0) z ^=")
