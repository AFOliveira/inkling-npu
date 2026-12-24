# the reading pattern of `up` (8 of 128 experts, 21.2 MB), reads only: what costs speed? args: kernel:threads ...
L = base.L; L.g_program(open("exp/pmu/m19_pat.cl").read().encode(), b"-cl-std=CL3.0 -cl-mad-enable", b"exp/pmu/out/m19_%d.bin" % (hash(open("exp/pmu/m19_pat.cl").read()) & 0xffffff)) >= 0 or print(L.g_msg()); Y = L.g_alloc(4096, 0); rng = np.random.default_rng(5); LY = [6, 7, 8, 9, 10, 11, 0, 1, 2, 20, 21, 22]; V = [L.g_view(base.EW[i], 128 * 3981312, 1) for i in LY]; PS = []
for _ in LY: p = np.ctypeslib.as_array((__import__("ctypes").c_int32 * 64).from_address(L.g_alloc(4096, 1))); p[8:16] = rng.choice(128, 8, replace=False); PS.append(p)
def add(n, v, p, th, lx): v = np.array([v, Y, p.ctypes.data], np.uint64); r = L.g_add(n, b"mpp", v.ctypes.data, th * 16, 1, lx * 16, 1, 0, 1, 64); assert r >= 0, L.g_msg(); return r
rs = []; SZ = 10616832 if args[0].startswith("dn") else 21233664
for a in args:
    n, th, *lx = a.split(":"); k = []
    for v, p in zip(V, PS): add(b"reset", v, p, 1, 1); k.append(add(n.encode(), v, p, int(th), int(lx[0]) if lx else 1))
    rs.append((a, k, []))
for _ in range(12):
    for a, k, t in rs: L.g_run(k[0] - 1, k[-1] + 1, 1, 1); sp = L.g_spans(); t += [sp[2 * c + 1] - sp[2 * c] for c in k]
for a, k, t in rs: m = np.array(t, float).reshape(12, -1); print(f"{a:16s} {np.median(t)/1e3:6.1f} us  {SZ/np.median(t):5.1f} GB/s   layers that run 3 times {SZ/np.median(m[:, :6]):5.1f}, others {SZ/np.median(m[:, 6:]):5.1f}")
