# every small kernel runs twice in a row in the real chain: first copy (cold) against second copy (warm)
e = load(args[0] if args else "twice"); L = base.L
for T in map(int, (args[1] if len(args) > 1 else "1,8").split(",")):
    fill(e); D = {}
    for i in range(12):
        e.prof = 1; e.run(ids[60:60 + T]); e.prof = 0; sp = L.g_spans(); prev = None
        for c in range(e.first, e.end):
            if not sp[2 * c]: continue
            n = L.g_name(c).decode(); d = (sp[2 * c + 1] - sp[2 * c]) / 1e3
            if prev == n: D.setdefault(n, [[], []])[1].append(d); D[n][0].append(pd); prev = None
            else: prev, pd = n, d
    print(f"T={T}: first -> second, us: " + "  ".join(f"{n} {np.median(a):.1f} -> {np.median(b):.1f}" for n, (a, b) in D.items() if n not in ("rows8",)))
