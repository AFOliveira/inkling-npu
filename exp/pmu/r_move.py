# finding 4: a step of moving the caches fails (driver out of memory). fit() says "not enough memory", which means that what is there stays usable: is that so? Blocks have contents here, and the commands work on
# the addresses recorded for each of them, as on the GPU: one writes keys and values, another reads them back
exec(open("/home/afonso/inkling-npu/exp/pmu/r_stub.py").read())
class Real(Lib):
    def g_alloc(s, n, host):
        if host: return super().g_alloc(n, 1)
        if s.hit("g_alloc"): return None
        a = np.zeros(n + 4096, np.uint8); p = a.ctypes.data + 4095 & ~4095; s.host[p] = a; s.size[p] = n; return p
    def g_free(s, p): del s.size[p]; s.host[p][:] = 0x55; s.host.pop(p)
    def g_copy(s, to, a, n): return -1 if super().g_copy(to, a, n) else (C.memmove(to, a, n), 0)[1]
    def g_submit(s, a, b, n, prof):
        e = s.e
        if a == 0:
            t = np.array(s.now); p = np.arange(s.at, s.at + n); s.sum = 0
            for v in range(3):
                q, r = ([s.args[10 * v + c, j] for j in range(3)] for c in (1, 2)); h = v + 1       # command 1 writes, command 2 reads
                for j in (0, 1):
                    w = np.ctypeslib.as_array((C.c_int32 * (8 * q[2] // 16 * 528)).from_address(q[j])); w[(h * (q[2] // 16) + p % q[2] // 16) * 528 + p % 16] = t + 1 + j
                    x = np.arange(0, s.at + n); w = np.ctypeslib.as_array((C.c_int32 * (8 * r[2] // 16 * 528)).from_address(r[j])); s.sum += (w[(h * (r[2] // 16) + x % r[2] // 16) * 528 + x % 16].astype(np.int64) * (x + 1)).sum()
        else: e.LG[:n] = 0; e.LG[0, 1000 + int(s.sum) % 90000] = 20
        return 0
Lib_, Lib = Lib, Real
class E(Stub):
    def start(s, toks, upto=None): s.L.now = toks; return super().start(toks, upto)
def new(ctx=20000): e = E("", ctx); e.kv = e.kv[:3] + e.kv[8:]; [e.uses.pop((v, k)) for v in range(3, 8) for k in ("K", "V", "cap")]; e.L.size = {p: e.L.size[p] for x in e.kv if x[3] for p in x[:2]}; return e
rng = np.random.default_rng(1); A, B_ = rng.integers(0, 200000, 4000).tolist(), rng.integers(0, 200000, 400).tolist(); ref = new(); ref.prefill(A); want = [int(ref.forward(B_[i:i + 20], raw=True).argmax()) for i in range(0, 400, 20)]; bad = 0
for name, k in ((None, 0), ("g_alloc", 1), ("g_alloc", 2), ("g_alloc", 4), ("g_copy", 1), ("g_copy", 9), ("g_copy", 20), ("g_setarg", 1), ("g_setarg", 2), ("g_setarg", 3), ("g_setarg", 6), ("g_setarg", 8), ("g_setarg", 9), ("g_setarg", 12)):
    e = new(); e.prefill(A); n0 = len(e.L.size); got, err = [], []
    if name: e.L.bad = {name: k}
    for i in range(0, 400, 20):
        for again in range(2):                                          # a step that fails is tried again, as the next request does
            try: y = e.forward(B_[i:i + 20], raw=True); got.append(int(y.argmax())); break
            except (gpu.NoRoom if hasattr(gpu, "NoRoom") else RuntimeError) as x: err.append(type(x).__name__)
    same = [g == w for g, w in zip(got, want)]; known_ = {p for x in e.kv if x[3] for p in x[:2]}; lost = [n for p, n in e.L.size.items() if p not in known_]; ok = all(same) and not lost; bad += not ok
    print(f"{'nothing fails' if not name else f'{name} fails at call {k}'}: {', '.join(err) or 'no error'}; {sum(same)} of {len(want)} later steps give the right token{'' if all(same) else ', first wrong one: step %d' % same.index(False)}; blocks nobody knows any more: {len(lost)}{', at 131,072 tokens %.0f MB' % (len(lost) * 131072 * 1056 / 1e6) if lost else ''}", flush=True)
# the same failure, and then something that fits in the old room: another, shorter conversation (the server's next request). No step of moving is tried again there
C_ = rng.integers(0, 200000, 600).tolist(); ref.reset(); want2 = [int(ref.forward(C_[i:i + 100], raw=True).argmax()) for i in range(0, 600, 100)]; wrong = []
for name, most in (("g_copy", 12), ("g_setarg", 28)):
    for k in range(1, most):
        e = new(); e.prefill(A); e.L.bad = {name: k}
        try: e.fit(5000); break
        except RuntimeError: pass
        e.reset(); got = [int(e.forward(C_[i:i + 100], raw=True).argmax()) for i in range(0, 600, 100)]; r = [e.L.args[10 * v + c, j] == e.kv[v][j] for v in range(3) for c in range(3) for j in range(3)]; wrong.append((name, k, sum(g != w for g, w in zip(got, want2)), r.count(False)))
print("then a new conversation of 600 tokens, which needs no growing (call that failed: wrong steps of 6, arguments that do not match):", *[f"{a} " + ", ".join(f"{k}: {w}/{m}" for b, k, w, m in wrong if b == a) for a in ("g_copy", "g_setarg")], sep="\n   ")
bad += any(w or m for _, _, w, m in wrong); print("no error was raised in any of these"); print("something was left wrong" if bad else "all right"); bye(bad > 0)
