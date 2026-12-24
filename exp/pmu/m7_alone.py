# small kernels: 48 of one kind in a chain with nothing else (their data stays in the cache) against their cost in the real chain. args: version
e = load(args[0] if args else "src"); L = base.L; al = "start pre rows8 rows16 qkv attn route router pick plan up down merge finish gate_down gate_up".split(); S = lambda n, off: L.g_skip(n.encode(), e.first, e.end, off); fill(e); out = []
for n in "qkv gate_up merge attn route router pre gate_down rows16 pick rows8 up down".split():
    a, b = [], []
    for i in range(12):
        t = pc(); e.run(ids[60:61]); a.append(pc() - t)
        if n != "pick": c = S(n, 1); t = pc(); e.run(ids[60:61]); b.append(pc() - t); S(n, 0)
    [S(m, 1) for m in al if m != n]; c = S(n, 0); w = []
    for i in range(12): t = pc(); e.run(ids[60:61]); w.append(pc() - t)
    [S(m, 0) for m in al]; out.append((n, c, (np.median(a) - np.median(b)) * 1e6 / c if b else 0, (np.median(w) * 1e6 - 95) / c)); fill(e, 8) if n in ("pick",) else None
print("us per kernel, in the real chain / alone with a warm cache:", " ".join(f"{n}({c}) {x:.0f}/{y:.0f}" for n, c, x, y in out))
