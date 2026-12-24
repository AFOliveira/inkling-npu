# pretend the loop gates (D down, F up) and the router (R) had only BITS bits, a scale per N columns
py("    def build(s):\n", f'''    def fakes(s):
        def fake(x, n, m={2 ** (BITS - 1) - 1}): y = x.reshape(-1, n).astype(np.float32); b = np.abs(y).max(1, keepdims=True) / m + 1e-12; x[...] = (np.rint(y / b) * b).astype(f16).reshape(x.shape)
        new = []
        for l in range(24):
            h = s.buf((1240 * H + 16384,), f16); s.L.g_copy(h.ctypes.data, s.HB[l], h.nbytes)
            if "R" in {K!r}: fake(h[88 * H:216 * H], {N})
            if "D" in {K!r}: fake(h[216 * H:728 * H], {N})
            if "F" in {K!r}: x = h[728 * H:1240 * H].reshape(-1, 64, 16).transpose(0, 2, 1).copy(); fake(x, {min(N, 64)}); h[728 * H:1240 * H] = x.transpose(0, 2, 1).ravel()
            p = s.buf(h.shape, f16, False); s.L.g_copy(p, h.ctypes.data, h.nbytes); new.append(p)
        s.HB = new
    def build(s):
        s.fakes()
''')
