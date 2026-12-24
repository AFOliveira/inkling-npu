# router, gates, sink and dynamic taps as INT8, one scale per row (gate_up: per column of the low-rank factor)
c = F["gpu.cl"]
def body(name, end, new):
    global c; i = c.index("SG kernel void " + name + "("); j = c.index(end, i); c = c[:i] + new + c[j:]
body("gate_down", "inline void experts_input", r'''#define RC8(p) convert_float8(as_char8(intel_sub_group_block_read_uc8(p)))
SG kernel void gate_down(global const uchar *QB, global const float *QS, global const float *GX, global const float *GS, global float *GZ, int i0, int ni) {
  int r = get_group_id(0), i = i0 + get_group_id(1) % ni, t = get_group_id(1) / ni; global const uchar *d = QB + DOWN + (i * 64 + r) * 2 * H; global const float *x = GX + (i * MT + t) * 2 * H; float a = 0, b = 0;
  LOOP for (int c = 0; c < H; c += 128) { a += sum8(RC8(d + c) * RF8(x + c)); b += sum8(RC8(d + H + c) * RF8(x + H + c)); }
  global const float *q = QS + 216 + (i * 64 + r) * 2; a = sub_group_reduce_add(a * GS[(i * MT + t) * 2] * q[0] + b * GS[(i * MT + t) * 2 + 1] * q[1]); if (!L) GZ[(i * MT + t) * 64 + r] = a;
}
''')
body("gate_up", "SG kernel void gate_norm", r'''SG kernel void gate_up(global const uchar *QB, global const float *QS, global float *GX, global const float *GZ, int i0, int ni) {
  int b = get_group_id(0), i = i0 + get_group_id(1) % ni, t = get_group_id(1) / ni; global const uchar *w = QB + FG + i * 128 * H + b * 1024; float f = 0, g = 0;
#define Z8(z, e) (float8)(sub_group_broadcast(z, e), sub_group_broadcast(z, e + 1), sub_group_broadcast(z, e + 2), sub_group_broadcast(z, e + 3), sub_group_broadcast(z, e + 4), sub_group_broadcast(z, e + 5), sub_group_broadcast(z, e + 6), sub_group_broadcast(z, e + 7))
  LOOP for (int q = 0; q < 64; q += 16) { float z = RF1(GZ + (i * MT + t) * 64 + q), zf = z * RF1(QS + 728 + i * 128 + q), zg = z * RF1(QS + 728 + i * 128 + 64 + q);
    uchar16 u = intel_sub_group_block_read_uc16(w + q * 16), v = intel_sub_group_block_read_uc16(w + 64 * H + q * 16);
    f += sum8(convert_float8(as_char8(u.lo)) * Z8(zf, 0) + convert_float8(as_char8(u.hi)) * Z8(zf, 8)); g += sum8(convert_float8(as_char8(v.lo)) * Z8(zg, 0) + convert_float8(as_char8(v.hi)) * Z8(zg, 8)); }
  global float *x = GX + (i * MT + t) * 2 * H + b * 16; intel_sub_group_block_write((global uint *)x, as_uint((1 - tanh(f)) * RF1(x) + tanh(g) * RF1(x + H)));
}
''')
body("rows16", "// causal 4-tap", r'''SG kernel void rows16(global const uchar *QB, global const float *QS, global const half *X, global float *Y) {
  int r = get_group_id(0), t = get_group_id(1); global const uchar *w = QB + r * H; global const half *x = X + ((r < 24 ? 0 : r < 56 ? 1 : 2) * MT + t) * H; float a = 0;
  LOOP for (int c = 0; c < H; c += 128) a += sum8(RC8(w + c) * F8(RH8(x + c))); a = sub_group_reduce_add(a) * XS * QS[r]; if (!L) Y[t * 88 + r] = a;
}
''')
body("router", "// the 8 experts of each token", r'''SG kernel void router(global const uchar *QB, global const float *QS, global const half *X, global float *RO) {
  int r = get_group_id(0), t = get_group_id(1); global const uchar *w = QB + ROUTER + r * H; global const half *x = X + t * H; float a = 0; LOOP for (int c = 0; c < H; c += 128) a += sum8(RC8(w + c) * F8(RH8(x + c)));
  a = sub_group_reduce_add(a) * XS * QS[88 + r]; if (!L) RO[t * 128 + r] = a;
}
''')
F["gpu.cl"] = c; g = F["gpu.py"]
for n in ("gate_down", "gate_up", "rows16", "router"): a = f'two("{n}", (HB, '; assert g.count(a) == 1, n; g = g.replace(a, f'two("{n}", (QB, s.QS[l], ')
g = g.replace("HV = vw(HB, (1240 * H + 16384) * 2);", "QB = s.QB[l]; QV = vw(QB, 1240 * H); HV = vw(HB, (1240 * H + 16384) * 2);").replace("[M if a is HB else a for a in args]", "[M if a is HB else N if a is QB else a for a in args]").replace("for M, lo, hi in ((HV, 1, HT), (HB, HT + 1, MT))", "for M, N, lo, hi in ((HV, QV, 1, HT), (HB, QB, HT + 1, MT))")
g = g.replace("    def build(s):\n", '''    def prepare(s):
        path = "models/i4cw"; idx = json.load(open(path + "/rest.json")); raw = np.memmap(path + "/rest.bin", np.uint8, "r"); s.QB, s.QS, jobs = [], [], []
        def get(k): o, d, sh = idx[k]; n = int(np.prod(sh)); return raw[o:o + n * np.dtype(d).itemsize].view(d).reshape(sh).astype(np.float32)
        def q8(a): m = np.abs(a).max(-1, keepdims=True) / 127 + 1e-12; return np.clip(np.rint(a / m), -127, 127).astype(np.int8), m[..., 0]
        for l in range(24):
            q, c = np.zeros((1240, H), np.int8), np.zeros(1240, np.float32); full, loop = l % 6 == 5, 6 <= l < 18
            q[:24], c[:24] = q8(get(f"{l}.sink").reshape(24, H)); q[88:216], c[88:216] = q8(get(f"{l}.gate").reshape(128, H))
            if full: q[24:56], c[24:56] = q8(get(f"{l}.k_dyn").reshape(32, H)); q[56:88], c[56:88] = q8(get(f"{l}.v_dyn").reshape(32, H))
            if loop:
                q[216:728], c[216:728] = q8(get(f"{l}.down").reshape(512, H)); w = np.stack([get(f"{l}.forget").reshape(4, H, 64), get(f"{l}.gain").reshape(4, H, 64)], 1).transpose(0, 1, 3, 2); a, m = q8(w)      # [i][f, g][64][H]
                q[728:] = a.reshape(4, 2, 64, H // 16, 16).transpose(0, 1, 3, 2, 4).reshape(512, H); c[728:] = m.ravel()
            b, k = s.buf((1240 * H,), np.uint8, False), s.buf((1240,), np.float32, False); s.QB.append(b); s.QS.append(k); jobs += [(q, 0, q.nbytes, b), (c, 0, c.nbytes, k)]
        s.fill(jobs)
    def build(s):
''', 1); F["gpu.py"] = g
