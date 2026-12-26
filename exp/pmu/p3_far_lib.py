# for scripts inside the bench (lab.py): engines of several versions at far positions. The big caches of the global layers exist once and are shared by all versions; every version overwrites what it reads itself.
# e = far(name, cap): engine with room for cap positions; fill_random(E, cap) or fill_state(E, p): valid contents, the second from a real text (p3_far_read.py)
import ctypes, glob; L = base.L; FAR = base.__dict__.setdefault("far_store", {}); GL = [v for v in range(48) if [*range(18), *range(6, 18), *range(6, 18), *range(18, 24)][v] % 6 == 5]; KB = 2112; ST = lambda p: f"exp/pmu/out/p3_far_state_{p}.bin"
def mem(): return int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1048576
def room(cap):
    """the shared caches for cap positions"""
    if FAR.get("cap", 0) != cap:
        [L.g_free(p) for a in FAR.pop("kv", {}).values() for p in a]; need = cap * KB * len(GL) / 2 ** 30; assert mem() - need > 4, f"{mem():.1f} GB free, the caches need {need:.1f}: 4 GB must stay"
        FAR["kv"] = {}; FAR["cap"] = cap; FAR["has"] = None
        for v in GL: a = [L.g_alloc(8 * (cap // 16) * KB, 0) for _ in "kv"]; assert all(a), L.g_msg().decode(); FAR["kv"][v] = a
    return FAR["kv"]
def drop(): [L.g_free(p) for a in FAR.pop("kv", {}).values() for p in a]; FAR.clear()
def far(name, cap):
    e = load(name); kv = room(cap); e.PF = cap - 1; e.cap = cap; e.fit = lambda n: None
    for v in GL:
        for k, kind, x in (("K", "p", kv[v][0]), ("V", "p", kv[v][1]), ("cap", "i", cap)):
            for c, j in e.uses[v, k]: e.ok(L.g_setarg(c, j, ord(kind), x))
        e.kv[v] = (*kv[v], cap, True)
    return e
def undo(e):
    """gives an engine its own small caches back, so that the usual tests can use it"""
    made.pop(e.key, None); L.g_drop(*e.cmds); [L.g_free(p) for p in e.mine]
def fill_random(E):
    r = np.random.default_rng(0); B = []
    for sc in (.05, .024): b = r.integers(-127, 128, (2048, KB), np.int8); b[:, 2048:] = np.full((2048, 16), sc, np.float32).view(np.int8); B.append(b)
    done = set()
    for e in E:
        for K, V, cap, full in e.kv:
            for X, b in zip((K, V), B):
                if X in done: continue
                done.add(X); n = 8 * (cap // 16)
                for o in range(0, n, 2048): L.g_copy(X + o * KB, b.ctypes.data, min(2048, n - o) * KB)
    FAR["has"] = "random"
def fill_state(E, p):
    """the state after p tokens of the real text into the shared caches (once) and every version's rings. The rings are filled again on every call"""
    f = open(ST(p), "rb"); a = np.empty(3 * sum(w for _, w in E[0].past), np.uint8); assert f.readinto(a.data) == a.nbytes; b = np.empty(1 << 26, np.uint8); known = FAR.get("has") == p
    for i, v in enumerate(range(48)):
        its = [e.kv[v] for e in E]; full = its[0][3]; P0 = [list(e_pieces(e, v, p)) for e in E]
        for k, (q, n) in enumerate(P0[0]):
            if full and known: f.seek(n, 1); continue
            for o in range(0, n, len(b)):
                m = min(len(b), n - o); assert f.readinto(b[:m].data) == m
                for j in range(1 if full else len(E)): L.g_copy(P0[j][k][0] + o, b.ctypes.data, m)
    for e in E:
        o = a.ctypes.data; e.reset(); e.n = e.hi = p
        for q, w in e.past:
            for j in (1, 2, 3): L.g_copy(q + (p - j & 511) * w, o, w); o += w
    FAR["has"] = p
def e_pieces(e, v, p):
    """what engine.pieces() yields for one visit"""
    K, V, cap, full = e.kv[v]; a, b = 0 if full else max(0, p - 1023) // 16, (p + 15) // 16; c = cap // 16; runs = [(a, b)] if a // c == (b - 1) // c else [(a, b // c * c), (b // c * c, b)]
    for X in (K, V):
        for h in range(8):
            for u, w in runs:
                if w > u: yield X + (h * c + u % c) * KB, (w - u) * KB
def save_state(e, p):
    a = np.empty(3 * sum(w for _, w in e.past), np.uint8); o = a.ctypes.data
    for q, w in e.past:
        for j in (1, 2, 3): L.g_copy(o, q + (p - j & 511) * w, w); o += w
    f = open(ST(p) + ".new", "wb"); f.write(a.data); b = np.empty(1 << 26, np.uint8)
    for v in range(48):
        for q, n in e_pieces(e, v, p):
            for k in range(0, n, len(b)): m = min(len(b), n - k); L.g_copy(b.ctypes.data, q + k, m); f.write(b[:m].data)
    f.close(); os.replace(ST(p) + ".new", ST(p)); FAR["has"] = p
TEXT = "exp/pmu/out/p3_far_ids.npy"
