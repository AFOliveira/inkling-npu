G = open("exp/pmu/v/d1_64/gpu.py").read()
def g(a, b, n=1):
    global G; assert G.count(a) == n, (a[:90], G.count(a)); G = G.replace(a, b)
i = G.index("    def prepare(s):"); j = G.index("    def build(s):"); G = G[:i] + G[j:]
g("ESZ = 3981312       # tokens per batch at most, ring of convolution inputs, ring of the sliding-window caches", "ESZ = 3981312       # tokens per batch at most, ring of convolution inputs, ring of the sliding-window caches\nA4, AV, AO, AZ = 0, 1888 * 4992, 1888 * 4992 + 1024 * H, 1888 * 4992 + 1024 * H + H * 3072      # a layer's attention weights: query, gate, distance and key rows INT4, value rows INT8, output rows INT8")
# loading
g('''        N = 1 << 25; free =''', '''        N = 8 * ESZ; free =''')
g('''            f, o, n, to = j; b = free.pop()
            if isinstance(f, str): s.read(f, o, n, b)
''', '''            f, o, n, to = j; b = free.pop()
            if isinstance(f, str) and f.endswith("experts.bin"): t = np.empty(n, np.uint8); s.read(f, o, n, t); R.LIB.pack_experts(ptr(t), ptr(b), n // ESZ)
            elif isinstance(f, str): s.read(f, o, n, b)
''')
g("        D = lambda n: s.buf((n,), np.uint8, False); AZ = 8576 * H + H * 3072\n", "        D = lambda n: s.buf((n,), np.uint8, False)\n")
i = G.index("        jobs = [(path + \"/experts.bin\""); j = G.index("        jobs.append((path + \"/rest.bin\", s.idx[\"Wu\"][0]")
G = G[:i] + '''        at = 0
        for n, r in (("Wq", 3072), ("Wg", 3072), ("Wr", 384), ("Wk", 1024), ("Wv", 1024), ("Wo", H)):
            for l in range(24): AS[l, at:at + r] = get(f"{l}.{n}.s")[:, 0].astype(np.float32) * (1 if n == "Wo" else 16) * {"Wq": lambda: get(f"{l}.qs").ravel(), "Wr": lambda: get(f"{l}.rs").ravel()}.get(n, lambda: 1)()
            at += r
        f4 = path + "/attn4.bin"
        if not os.path.exists(f4):                                           # once: INT8 -> INT4 for the matrices that lose nothing by it
            o = np.empty(AV, np.uint8)
            with open(f4 + ".new", "wb") as f:
                for l in range(24): w = np.concatenate([np.asarray(get(f"{l}.{n}")).reshape(-1, H) for n in ("Wq", "Wg", "Wr", "Wk")]); c = AS[l, :7552].copy(); R.LIB.int4_rows(ptr(w), ptr(c), 7552, ptr(o)); f.write(o.data)
            os.replace(f4 + ".new", f4)
        jobs = [(path + "/experts.bin", exp[l]["offset"], 128 * ESZ, s.EW[l]) for l in range(24)]
        for l in range(24): jobs += [(f4, l * AV, AV, s.AW[l]), (path + "/rest.bin", s.idx[f"{l}.Wv"][0], 1024 * H, s.AW[l] + AV), (path + "/rest.bin", s.idx[f"{l}.Wo"][0], H * 3072, s.AW[l] + AO)]
''' + G[j:]
# building
i = G.index("        HT = 4\n"); j = G.index("            if bound: blocks.append(src)\n        t = {b: a")
G = G[:i] + '''        def past(p, n):
            """p seen past the GPU cache. Weights are read once per batch, so in the cache they only push out what the next kernels need: their code and the states"""
            assert n >= 4 << 20, "the driver takes small blocks from a pool, and a view of one shows the start of the pool"; v = s.L.g_view(p, n, 1); assert v, s.L.g_msg().decode(); return ("m", v)
        plan, bl = [], []                                                    # per visit: which earlier states it reads
        for v, l in enumerate(LAYERS):
            src = v
            if v == 6: first = list(bl)
            if v in (18, 30): bank = (bl[2], v); src, bl = 6, list(first)
            plan.append((I4(*bl), I4(len(bl), src, *(bank if 18 <= v < 42 else (0, 0)))))
            if l % 6 == 0: bl.append(src)
        for v, l in enumerate(LAYERS):
            full, bound, loop = l % 6 == 5, l % 6 == 0, 18 <= v < 42; multi = full or loop; blk, cfg = plan[v]; cap = s.PF + 1 if full else s.win
            FB, HB, AS, ES = s.FB[l], s.HB[l], s.AS[l], s.ES[l]; AW, HV, EV = past(s.AW[l], AZ), past(HB, (1240 * H + 16384) * 2), past(s.EW[l], 128 * ESZ)
            KR, VR, AR, MR, KC, VC = D(RR, 1024, t=h2), D(RR, 1024, t=h2), D(RR, H, t=h2), D(RR, H, t=h2), D(8, cap, 128, t=h2), D(8, cap, 128, t=h2); s.kv.append((KC, VC, cap, full)); s.past += [(KR, 2048), (VR, 2048), (AR, 2 * H), (MR, 2 * H)]
            def two(name, A, B, few, args, *shape, par=0): return add(name, (A, *args), *shape, 1, par, 1, few), add(name, (B, *args), *shape, 1, par, few + 1, MT)      # few tokens: past the cache; many share the weights: through it
            def gates(i0, n):
                if loop: two("gate_down", HV, HB, 4, (GX, GS, GZ, i(i0), i(n)), 64 * 16, n, 16); two("gate_up", HV, HB, 4, (GX, GZ, i(i0), i(n)), 144 * 16, n, 16); add("gate_norm", (FB, GX, X, XE, i(i0), i(n), i(full), loc(18 * 8)), wide, n, wide)
            def fetch(what, n, v, par): add("fetch", (HN, s.FB[LAYERS[v]], HB, KC, VC, U, *plan[v], i(cap), i(what), P), n * 16, 1, 16, par=par)      # small data for the next kernels, while a big one runs
            if v == 0: fetch(0, 34, 0, 1)
            c = add("pre", (HN, FB, X, GX, GS, blk, cfg, i(full), i(loop), loc(18 * 8)), wide, 3 if multi else 1, wide); gates(0, 3)
            fetch(1, 132, v, 0); add("rows4", (AW, X, Y, U, i(multi)), 1888 * 16, 1, 16, 8, 1); add("rows8", (AW, AS, X, Y, U, i(H), i(8576), i(multi), i(AV - 7552 * H), i(7552)), 256 * 16, 1, 16, 8, 1); two("rows16", HV, HB, 4, (X, SK), (88 if full else 24) * 16, 1, 16, par=1)
            add("qkv", (Y, SK, FB, HB, Q, KR, VR, KC, VC, B, U, i(full), i(cap)), 64 * 16, 1, 16); add("attn", (Q, KC, VC, B, SK, Y, O, U, i(full), i(cap), loc(16 * 400)), 256, 8, 256)
            add("rows8", (AW, AS + 8576 * 4, O, AY, U, i(3072), i(H), i(0), i(AO), i(0)), H // 4 * 16, 1, 16, 8)
            add("route", (HS, HN, FB, AY, AR, PART, X, XE, GX, GS, U, blk, cfg, i(bound), i(loop), loc(18 * 8)), wide, 1, wide); gates(3, 1); two("router", HV, HB, 4, (X, RO), 128 * 16, 1, 16); add("pick", (RO, FB, ID, WT, P, U), 16, 1, 16); add("plan", (ID, P, U, loc(128)), 1, 0, 1, lo=2)
            if v < 47: fetch(0, 34, v + 1, 0)
            for W, a, b in ((EV, 1, 8), (s.EW[l], 9, MT)): add("up", (W, ES, XE, ZE, P), 1024 * 16, 0, 16, 1, v < 47, a, b); add("down", (W, ES, ZE, YE, P), 1024 * 16, 0, 16, 1, 0, a, b)
            e = add("merge", (YE, WT, FB, MR, PART, HS, HN, U, i(v + 1), loc(18 * 8)), wide, 1, wide); s.vis.append((c, e + 1))
''' + G[j:].replace("            if bound: blocks.append(src)\n", "", 1)
g("I4(*blocks), I4(len(blocks), 48)", "I4(*bl), I4(len(bl), 48)"); g("(vw(s.WU, (NV + 2) * H), s.US,", "(past(s.WU, (NV + 2) * H), s.US,"); g("s.first = s.L.g_count(); blocks = []; s.vis", "s.first = s.L.g_count(); s.vis")
open("src/gpu.py", "w").write(G)
