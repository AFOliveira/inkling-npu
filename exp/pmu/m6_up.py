# the first expert matrix (8 experts, 4608 units of 2+2 rows): what limits it? each kernel 20 times in a chain on other experts
L = base.L; H = 2304; e = load("src"); src0 = open("src/gpu.cl").read(); ESZ = 3981312
head = "SG kernel void %s(global const uchar *EW, global const half *XE, global half *ZE, int off) { int ng = get_num_groups(0); for (int u = get_group_id(0); u < 4608; u += ng) { int ex = (u / 576 * 13 + off) & 127, r = u %% 576 * 2; global const uchar *W = EW + (long)ex * 3981312 + r * 1152; %s } }\n"
fin = " float s = 0; for (int i = 0; i < 4; i++) s += sub_group_reduce_add(a[i]); if (!L) ZE[u] = convert_half(s);"
K = {
 "as_is": "float a[4] = {0,0,0,0}; for (int c = 0; c < 9; c++) { half8 x[2] = {RH8(XE + c * 256), RH8(XE + c * 256 + 128)}; half8 ev = EVEN(x), od = ODD(x); for (int i = 0; i < 4; i++) { uchar8 w = intel_sub_group_block_read_uc8(W + ((i & 1) + (i >> 1) * I) * 1152 + c * 128); half8 lo = convert_half8(as_char8(w << (uchar8)4)), hi = convert_half8(as_char8(w & (uchar8)0xF0)); a[i] = MAD8(lo, ev, MAD8(hi, od, a[i])); } }" + fin,
 "read_only": "uchar8 a = 0; for (int c = 0; c < 9; c++) for (int i = 0; i < 4; i++) a ^= intel_sub_group_block_read_uc8(W + ((i & 1) + (i >> 1) * I) * 1152 + c * 128); if (a.s0 + a.s1 + a.s2 + a.s3 + a.s4 + a.s5 + a.s6 + a.s7 == 1999) ZE[u] = 1;",
 "read_only_512": "uchar16 a = 0; for (int i = 0; i < 4; i++) { global const uchar *q = W + ((i & 1) + (i >> 1) * I) * 1152; for (int c = 0; c < 4; c++) a ^= intel_sub_group_block_read_uc16(q + c * 256); a.lo ^= intel_sub_group_block_read_uc8(q + 1024); } a.lo ^= a.hi; if (a.s0 + a.s1 + a.s2 + a.s3 + a.s4 + a.s5 + a.s6 + a.s7 == 1999) ZE[u] = 1;",
 "compute_only": "float a[4] = {0,0,0,0}; W = EW + (long)((off & 1) * 4 + (get_group_id(0) & 3)) * 4608; for (int c = 0; c < 9; c++) { half8 x[2] = {RH8(XE + c * 256), RH8(XE + c * 256 + 128)}; half8 ev = EVEN(x), od = ODD(x); for (int i = 0; i < 4; i++) { uchar8 w = intel_sub_group_block_read_uc8(W + i * 1152 + c * 128); half8 lo = convert_half8(as_char8(w << (uchar8)4)), hi = convert_half8(as_char8(w & (uchar8)0xF0)); a[i] = MAD8(lo, ev, MAD8(hi, od, a[i])); } }" + fin,
 "rows_together": "float a[4] = {0,0,0,0}; W = EW + (long)ex * 3981312 + (long)(u % 576) * 4608; for (int c = 0; c < 9; c++) { half8 x[2] = {RH8(XE + c * 256), RH8(XE + c * 256 + 128)}; half8 ev = EVEN(x), od = ODD(x); for (int i = 0; i < 4; i++) { uchar8 w = intel_sub_group_block_read_uc8(W + i * 1152 + c * 128); half8 lo = convert_half8(as_char8(w << (uchar8)4)), hi = convert_half8(as_char8(w & (uchar8)0xF0)); a[i] = MAD8(lo, ev, MAD8(hi, od, a[i])); } }" + fin,
 "x_kept": "float a[4] = {0,0,0,0}; for (int c = 0; c < 9; c++) { half8 ev = X[2 * c], od = X[2 * c + 1]; for (int i = 0; i < 4; i++) { uchar8 w = intel_sub_group_block_read_uc8(W + ((i & 1) + (i >> 1) * I) * 1152 + c * 128); half8 lo = convert_half8(as_char8(w << (uchar8)4)), hi = convert_half8(as_char8(w & (uchar8)0xF0)); a[i] = MAD8(lo, ev, MAD8(hi, od, a[i])); } }" + fin}
code = src0 + "".join(head % ("t_" + k, v) for k, v in K.items() if k != "x_kept") + (head % ("t_x_kept", K["x_kept"])).replace("int ng =", "half8 X[18]; for (int c = 0; c < 9; c++) { half8 x[2] = {RH8(XE + c * 256), RH8(XE + c * 256 + 128)}; X[2 * c] = EVEN(x); X[2 * c + 1] = ODD(x); } int ng =")
e.ok(L.g_program(code.encode(), b"-cl-std=CL3.0 -cl-mad-enable -cl-no-signed-zeros -DMT=64 -DRR=128 -DFLOOR=8192", f"exp/pmu/out/m6_{hashlib.sha1(code.encode()).hexdigest()[:8]}.bin".encode()))
def add(name, args, gx, gy, lx): args = [x if isinstance(x, tuple) else ("p", x) for x in args]; v = np.array([x[1] for x in args], np.uint64); return e.ok(L.g_add(name.encode(), "".join(x[0] for x in args).encode(), v.ctypes.data, gx, gy, lx, 1, 0, 1, 64))
X = L.g_alloc(1 << 20, 0); Y = L.g_alloc(1 << 20, 0); N = 20; R = {}
for k in K:
    for ng in (1024, 4608) if k == "as_is" else (1024,):
        ks = [add("t_" + k, (base.EW[(i * 7) % 24], X, Y, ("i", i)), ng * 16, 1, 16) for i in range(N)]; R[k, ng] = (ks[0], ks[-1] + 1, [])
for _ in range(12):
    for a, b, t in R.values(): q = pc(); L.g_run(a, b, 1, 0); t.append(pc() - q)
for (k, ng), (_, _, t) in R.items(): m = np.median(t) / N * 1e6; print(f"{k:14} {ng} threads' worth: {m:.0f} us per layer = {4608*4608/m/1e3:.0f} GB/s")
[L.g_free(p) for p in (X, Y)]
