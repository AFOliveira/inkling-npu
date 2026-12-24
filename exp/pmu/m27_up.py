# median time of up and down over all visits, for several versions in turn (their results may be garbage: number of experts is printed as a check). args: versions; T
Ts = [int(a) for a in args if a.isdigit()] or [1, 8]; V = [a for a in args if not a.isdigit()]; L = base.L
for T in Ts:
    R = {v: ([], []) for v in V}
    for k in range(0, len(V), 2):
        for v in V[k:k + 2] + ["src"]: load(v)
        for r in range(9):
            for v in V[k:k + 2]:
                e = load(v)
                if r == 0: fill(e)
                e.prof = 1; e.run(ids[60:60 + T]); e.prof = 0; sp = L.g_spans(); x = {"up": 0, "down": 0}
                for c in range(e.first, e.end):
                    n = L.g_name(c).decode()
                    if n in x and sp[2 * c]: x[n] += (sp[2 * c + 1] - sp[2 * c]) / 48e3
                if r: R[v][0].append(x["up"]); R[v][1].append(x["down"])
    print(f"T={T}: " + "  ".join(f"{v} up {np.median(a):.0f} down {np.median(b):.0f}" for v, (a, b) in R.items()) + "  us per visit")
