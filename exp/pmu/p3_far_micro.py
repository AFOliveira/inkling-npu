# kernels of the far attention alone, on the real inputs of one global visit (p3_far_dump.py + state file). In the bench: args CASES.py position tokens,.. visit rounds [sets,..|-|all]; outside: compiles only, nice -n 19 taskset -c 20,21 .venv/bin/python exp/pmu/p3_far_micro.py CASES.py
# CASES.py: PROGS = {key: (file.cl, more options)}, CASES = {label: (key, [(kernel, [arguments: buffer names, "i:4", "l:2048"], gx, gy, lx, per)], least, most tokens)}; the first case that fits is the reference. Position beyond the state file: its blocks again and again
import sys, os, pickle, hashlib, time; import numpy as np
bench = "base" in globals(); A = args if bench else sys.argv[1:]; exec(open(A[0]).read())
if not bench: os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/../.."); sys.path.insert(0, "src"); import gpu; L = gpu.library(); first = 1
else: L = base.L
OPT = "-cl-std=CL3.0 -cl-mad-enable -cl-no-signed-zeros -DBIG -cl-intel-256-GRF-per-thread -DMT=256 -DRR=512 -DFLOOR=8192 -DNVR=200060 "; prog = {}
for key, (f, o) in PROGS.items():
    src = open(f).read(); o = OPT + o; b = f"exp/pmu/out/k_far_{hashlib.sha1((src + o).encode()).hexdigest()[:12]}.bin"
    if not bench:
        if os.path.exists(b): continue
        t = time.time(); r = (L.g_init if first else L.g_program)(src.encode(), o.encode(), b.encode()); first = 0; print(key, f"{time.time() - t:.0f} s", "ok" if r >= 0 else L.g_msg().decode()[:3000], flush=True)
    else: prog[key] = L.g_program(src.encode(), o.encode(), b.encode()); assert prog[key] >= 0, L.g_msg().decode()[:1500]
if bench:
    p, vis, R = int(A[1]), int(A[3]), int(A[4]); TT = [int(x) for x in A[2].split(',')]; STP = 30464; cap = (p + 256 + 4095) // 4096 * 4096; GL = [v for v in range(48) if [*range(18), *range(6, 18), *range(6, 18), *range(18, 24)][v] % 6 == 5]; NB = (STP + 15) // 16; KB = 2112; D = np.load(f"exp/pmu/out/p3_far_dump_{STP}.npz"); mine = []
    F = np.memmap(f"exp/pmu/out/p3_far_state_{STP}.bin", np.uint8, "r"); o = sum(w for _, w in base.past) * 3
    for v in range(48):
        n = (NB - (0 if v in GL else max(0, STP - 1023) // 16)) * KB
        if v == vis: KV = F[o:o + 16 * n].reshape(2, 8, NB, KB)
        o += 16 * n
    def dev(n): x = L.g_alloc(int(n) + 4095 & ~4095, 0); assert x, L.g_msg().decode(); mine.append(x); return x
    def put(x, w): a = np.asarray(x); a = np.ascontiguousarray(np.concatenate([a] * (-(-w // a.nbytes)))[:w // (a.nbytes // len(a))]); q = dev(a.nbytes); L.g_copy(q, a.ctypes.data, a.nbytes); return q
    try:
        BUF = {}; nb = cap // 16
        for i, k in enumerate(("KC", "VC")):
            BUF[k] = q = dev(8 * nb * KB)
            for h in range(8):
                for b in range(0, nb, NB): m = min(NB, nb - b); a = np.ascontiguousarray(KV[i, h, :m]); L.g_copy(q + (h * nb + b) * KB, a.ctypes.data, a.nbytes)
        q8 = lambda k, w: D[f"{k}{vis}"].reshape(64, -1).view(np.uint8); BUF["Q"] = put(q8("Q", 0), 256 * 24 * 256); BUF["B"] = put(q8("B", 0), 256 * 24 * 4224); BUF["SK"] = put(q8("SK", 0), 256 * 352); BUF["Y"] = put(q8("Y", 0), 256 * (q8("Y", 0).shape[1])); PSN = 256 * 24 * 2176 * 4; BUF["PS"] = dev(PSN); BUF["O"] = dev(256 * 6144); u = np.zeros(64, np.int32); u[:] = p; BUF["U"] = put(u, 256); BUF["X"] = dev(1 << 24)
        n0 = L.g_count(); at = {}; lab = {}
        for c, (key, ks, *lh) in CASES.items():
            L.g_use(prog[key]); at[c] = L.g_count()
            for i, (k, a, gx, gy, lx, per) in enumerate(ks):
                x = [("p", BUF[y]) if y in BUF else ("i", cap) if y == "cap" else ("i", int(y[2:])) if y[0] == "i" else ("l", int(y[2:])) for y in a]; v = np.array([y[1] for y in x], np.uint64); r = L.g_add(k.encode(), "".join(y[0] for y in x).encode(), v.ctypes.data, gx, gy, lx, per, 0, *(lh or (1, 256))); assert r >= 0, L.g_msg().decode(); lab[r] = c if len(ks) == 1 else f"{c}:{k}"
        end = L.g_count(); L.g_use(base.main); ends = [*at.values(), end][1:]; L.g_at(0); rng = np.random.default_rng(1)
        def go(c): a, b = at[c], ends[list(at).index(c)]; r = L.g_run(a, b, T, 1); assert r >= 0, L.g_msg().decode(); s = L.g_spans(); return [(int(s[2 * i]), int(s[2 * i + 1]), lab[i]) for i in range(a, b)]
        t0 = pc()
        for T in TT:
         ref = None; names = [c for c in at if (CASES[c] + (1, 256))[2] <= T <= (CASES[c] + (1, 256))[3]]; tm = {c: [] for c in names}; out = np.empty(T * 24 * 2176, np.float32)
         for c in names:
             z = np.zeros(PSN // 4, np.float32); L.g_copy(BUF["PS"], z.ctypes.data, PSN); go(c); L.g_copy(out.ctypes.data, BUF["PS"], out.nbytes); x = out.reshape(T, 24, 2176)[:, :, :2064].copy()
             if ref is None: ref = x
             d = np.abs(x - ref); print(f"{c}: sums {'identical' if (x == ref).all() else f'differ by {d.max() / np.abs(ref).max():.2e} of the largest, {(d > 0).mean() * 100:.1f}% of all'}", "" if np.isfinite(x).all() else "NOT FINITE")
         for r in range(R):
             for i in rng.permutation(len(names)): c = names[i]; k = go(c); tm[c].append((k[-1][1] - k[0][0]) / 1e6)
         A0 = np.array(tm[names[0]]); print(f"position {p}, {T} tokens, visit {vis}, {R} rounds in {pc() - t0:.1f} s, {rd('/sys/class/drm/card1/gt_act_freq_mhz')} MHz {temp()}C")
         for c in names: x = np.array(tm[c]); q = x / A0; print(f"  {c:24s} {np.median(x):8.3f} ms (least {x.min():.3f})  {100 * (np.median(q) - 1):+6.1f}% ± {125 * q.std() / len(q) ** .5:.1f}")
         if len(A) > 5 and A[5] != "-":
             sys.path.insert(0, "exp/pmu"); import oa, importlib; importlib.reload(oa); O = oa.OA(); W = 2 ** 31 * oa.NS; S = "ComputeBasic Ext1 Ext4 Ext6 Ext13 Ext15 Ext21 Ext23 Ext173 Ext174 Ext175 Ext176 Ext183 Ext8 Ext500 Ext1005 Ext229 Ext116".split() if A[5] == "all" else A[5].split(","); res = {}
             for st in S:
                 O.open(st); K = []
                 with O:
                     for _ in range(max(1, round(60 / sum(np.median(x) for x in tm.values())))): K.append([y for c in names for y in go(c)])
                     time.sleep(.012)
                 t, d, v = O.values(); O.L.oa_close(); s = round((K[0][0][0] - t[0]) / W) * W; u = [j for j in range(v.shape[1]) if v[:, j].std() > 0]; res[st] = dict(t=t, d=d, v=v[:, u].astype(np.float32), k=[O.k[j] for j in u], why=O.why, K=[[(a - s, b - s, n) for a, b, n in x] for x in K], lost=O.L.oa_lost())
             f = f"exp/pmu/out/oa_far_{os.path.basename(A[0])[:-3]}_{T}_{p}.pkl"; pickle.dump(res, open(f, "wb")); print(f, f"{pc() - t0:.0f} s")
    finally: L.g_drop(n0, L.g_count()) if "n0" in globals() else 0; [L.g_free(x) for x in mine]
