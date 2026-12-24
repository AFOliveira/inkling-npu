c = F["gpu.cl"]
c = c.replace("int multi, int skip) { \\\n", "int multi, int skip, int from) { \\\n").replace("int row = get_group_id(0) * 4, T = U[0];", "int row = from + get_group_id(0) * 4, T = U[0];")
i = c.index("// draft model, one link of its chain"); c = c[:i] + r'''// the same for INT4 rows with a scale per 48 columns (lane l over 3 blocks of 256): per 4 rows 4 x 1152 bytes, then 4 x 3 x 16 scales
#define X4S(RN, n, o, at) half8 x[n]; for (int j = 0; j < n; j++) x[j] = RH8(x0 + (t + o + j) * H + at); for (int r = 0; r < RN; r++) for (int j = 0; j < n; j++) a[r][o + j] += convert_float(hsum8(w[r] * x[j])) * z[r];
#define ROWS4(N, RN, A, B, B2) LOOP for (int p = 0; p < 4; p += RN) { float a[RN][N]; for (int r = 0; r < RN; r++) for (int j = 0; j < N; j++) a[r][j] = 0; \
  LOOP for (int m = 0; m < 3; m++) { float z[RN]; for (int r = 0; r < RN; r++) z[r] = convert_float(RH1(sc + (p + r) * 48 + m * 16)); \
    LOOP for (int c = m * 768; c < m * 768 + 768; c += 256) { uchar8 u[RN]; half8 w[RN]; for (int r = 0; r < RN; r++) u[r] = intel_sub_group_block_read_uc8(W + (p + r) * I + c / 2); \
      for (int r = 0; r < RN; r++) w[r] = convert_half8(as_char8(u[r] << (uchar8)4)); { X4S(RN, A, 0, c) } B for (int r = 0; r < RN; r++) w[r] = convert_half8(as_char8(u[r] & (uchar8)0xF0)); { X4S(RN, A, 0, c + 128) } B2 } } \
  for (int r = 0; r < RN; r++) for (int j = 0; j < N; j++) { float v = sub_group_reduce_add(a[r][j]); if (!L) Y[(t + j) * ROWS + row + p + r] = v; } }
#define RH1(p) as_half(intel_sub_group_block_read_us((global const ushort *)(p)))
SG kernel void rows4(global const uchar *W0, global const half *X, global float *Y, global const int *U, int multi) {
  int g = get_group_id(0), row = g * 4, T = U[0]; global const uchar *W = W0 + (long)g * 4992; global const half *sc = (global const half *)(W + 4 * I), *x0 = X + (multi && row >= R_K ? MT * H : 0);
  int t = get_group_id(1) * 8; switch (min(8, T - t)) { case 1: ROWS4(1, 4, 1, , ) break; case 2: ROWS4(2, 4, 2, , ) break; case 3: ROWS4(3, R3, 3, , ) break; case 4: ROWS4(4, R3, 4, , ) break; case 5: case 6: ROWS4(6, 2, 3, { X4S(2, 3, 3, c) }, { X4S(2, 3, 3, c + 128) }) break; default: ROWS4(8, 2, 4, { X4S(2, 4, 4, c) }, { X4S(2, 4, 4, c + 128) }) }
}
''' + c[i:]; F["gpu.cl"] = c
g = F["gpu.py"]
a = "rows(AV, AS, X, Y, U, i(H), i(8576), i(multi), i(0), R=8576, par=1)"; assert g.count(a) == 1
g = g.replace(a, "add('rows4', (vw(s.A4[l], 1888 * 4992), X, Y, U, i(multi)), 1888 * 16, 1, 16, 8, 1); rows(AV, AS, X, Y, U, i(H), i(8576), i(multi), i(0), i(7552), R=1024, par=1)")
g = g.replace("i(0), i(8576 * H), R=H)", "i(0), i(8576 * H), i(0), R=H)").replace("i(H), i(NV + 2), i(0), i(0))", "i(H), i(NV + 2), i(0), i(0), i(0))")
g = g.replace("    def build(s):\n", '''    def prepare(s):
        lib = ctypes.CDLL("exp/pmu/out/libi4.so"); lib.i4rows.restype = ctypes.c_double; lib.i4rows.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long, ctypes.c_long, ctypes.c_void_p]
        path = "models/i4cw"; idx = json.load(open(path + "/rest.json")); raw = np.memmap(path + "/rest.bin", np.uint8, "r"); s.A4 = [s.buf((1888 * 4992,), np.uint8, False) for _ in range(24)]; o = np.empty(1888 * 4992, np.uint8)
        def get(k): q, d, sh = idx[k]; n = int(np.prod(sh)); return raw[q:q + n * np.dtype(d).itemsize].view(d).reshape(sh)
        for l in range(24):
            w, c = [], []
            for n, r in (("Wq", 3072), ("Wg", 3072), ("Wr", 384), ("Wk", 1024)): w.append(np.asarray(get(f"{l}.{n}")).reshape(r, H).view(np.int8)); c.append(get(f"{l}.{n}.s")[:, 0].astype(np.float32) * 16 * {"Wq": lambda: get(f"{l}.qs").ravel(), "Wr": lambda: get(f"{l}.rs").ravel()}.get(n, lambda: 1)())
            w, c = np.ascontiguousarray(np.concatenate(w)), np.ascontiguousarray(np.concatenate(c), np.float32); s.err = lib.i4rows(w.ctypes.data, c.ctypes.data, 7552, H, o.ctypes.data); s.ok(s.L.g_copy(s.A4[l], o.ctypes.data, o.nbytes))
    def build(s):
''', 1); F["gpu.py"] = g
