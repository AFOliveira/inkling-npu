# 1. g_setarg of the new library (a context of its own, one tiny kernel)  2. growing at real sizes: time, memory, and the same logits to the bit before and after
exec(open("exp/pmu/d_lib.py").read()); mem = lambda: int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) / 1048576
N = ctypes.CDLL("exp/pmu/v/D_grow/libgpu.so"); N.g_msg.restype = ctypes.c_char_p; N.g_alloc.restype = ctypes.c_void_p; N.g_alloc.argtypes = [ctypes.c_size_t, ctypes.c_int]; N.g_add.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p] + [ctypes.c_long] * 3 + [ctypes.c_int] * 4; N.g_setarg.argtypes = [ctypes.c_int] * 3 + [ctypes.c_int64]
r = N.g_init(b"kernel void put(global int *a, int v) { a[get_global_id(0)] = v + (int)get_global_id(0); }", b"-cl-std=CL3.0", b"exp/pmu/out/d_put.bin"); assert r == 0, N.g_msg(); A, B = (np.ctypeslib.as_array((ctypes.c_int32 * 1024).from_address(N.g_alloc(4096, 1))) for _ in "ab"); A[:] = B[:] = 0
v = np.array([A.ctypes.data, 100], np.int64); c = N.g_add(b"put", b"pi", v.ctypes.data, 16, 1, 16, 1, 0, 1, 256); assert c >= 0; N.g_run(c, c + 1, 1, 0); one_ = A[:3].tolist(); A[:] = 0; assert N.g_setarg(c, 0, ord("p"), B.ctypes.data) == 0 and N.g_setarg(c, 1, ord("i"), -7) == 0; N.g_run(c, c + 1, 1, 0); print("g_setarg:", one_, "->", B[:3].tolist(), "old buffer", A[:3].tolist(), "OK" if one_ == [100, 101, 102] and B[:3].tolist() == [-7, -6, -5] and not A.any() else "WRONG", "; bad argument number:", N.g_setarg(c, 9, ord("i"), 1), N.g_msg().decode())
E = grown("D_grow", 262144); G = type(E).fit.__globals__; r = np.random.default_rng(0); m0 = mem(); E.reset(); print(f"room for {E.cap}, {m0:.1f} GB available, most() {E.most()}")
P = int(args[0]) if args else 60000; t = pc(); E.fit(P); dt = pc() - t; print(f"for {P} tokens at once: room for {E.cap}, {dt*1e3:.0f} ms, {m0 - mem():.2f} GB")
for K, V, cap, full in E.kv:                                                # plausible values, the same for a block wherever it lies
    for X, sc in ((K, .05), (V, .024)):
        b = r.integers(-127, 128, (cap // 16, 2112), np.int8); b[:, 2048:] = np.full((cap // 16, 16), sc, np.float32).view(np.int8)
        for h in range(8): base.L.g_copy(X + h * (cap // 16) * 2112, np.roll(b, h * 7, 0).ctypes.data, b.nbytes)
q = ids[:40]
def look(): y = [E.check(q[:8]).copy(), E.check(q[:1]).copy()]; E.run(q[:40]); E.head(32, 8); y.append(E.LG[:8, :y[0].shape[1]].copy()); return np.concatenate(y)
E.n = E.hi = P; a = look(); assert np.isfinite(a).all(); bad = 0
for step in range(4):
    c0 = E.cap; m1 = mem(); t = pc(); want = c0 + 1
    try: E.fit(want)
    except R_.NoRoom as x: print(x); break
    dt = pc() - t; ok = np.array_equal(a, look()); bad += not ok; print(f"{c0} -> {E.cap}: {dt*1e3:.0f} ms, {m1 - mem():.2f} GB more; logits {'identical' if ok else 'DIFFERENT'}", flush=True)
G["available"], real = (lambda: 5 << 30), G["available"]; E.n = 0; E.reset(); t = pc(); E.fit(100); G["available"] = real; print(f"back to {E.cap}: {(pc()-t)*1e3:.0f} ms, {m0 - mem():.2f} GB held now"); time.sleep(12); print(f"12 s later {m0 - mem():.2f} GB"); print("all identical" if not bad else f"{bad} DIFFERENT")
