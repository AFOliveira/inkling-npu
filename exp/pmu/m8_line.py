# timeline of one batch in the real chain: per kernel the running time, and the gap before it. args: version, batch sizes, visit to print
e = load(args[0] if args else "src"); L = base.L
for T in map(int, (args[1] if len(args) > 1 else "1,8").split(",")):
    fill(e); plain, prof, D, G, W = [], [], {}, {}, []
    for i in range(12 if T < 16 else 4):
        t = pc(); e.run(ids[60:60 + T]); plain.append(pc() - t); e.prof = 1; t = pc(); e.run(ids[60:60 + T]); prof.append(pc() - t); e.prof = 0; sp = L.g_spans(); last = 0; w = []
        for c in range(e.first, e.end):
            a, b = sp[2 * c], sp[2 * c + 1]
            if not a: continue
            n = L.g_name(c).decode(); D.setdefault(n, []).append((b - a) / 1e3); last and G.setdefault(n, []).append((a - last) / 1e3); last = max(last, b); w.append((n, a, b))
        W.append((w[-1][2] - w[0][1]) / 1e6)
    k = len(plain); print(f"T={T}: {np.median(plain)*1e3:.1f} ms plain, {np.median(prof)*1e3:.1f} with profiling, first start to last end {np.median(W):.1f} ms, gaps {sum(sum(v) for v in G.values())/k/1e3:.1f} ms")
    print("   us each (count): " + "  ".join(f"{n} {np.median(v):.0f} ({len(v)//k}) +{np.median(G.get(n, [0])):.1f}" for n, v in D.items())); print("   ms in all: " + "  ".join(f"{n} {sum(v)/k/1e3:.2f}" for n, v in sorted(D.items(), key=lambda x: -sum(x[1]))))
    if len(args) > 2: v = int(args[2]); lo, hi = e.vis[v]; t0 = sp[2 * lo]; print("   visit", v, " ".join(f"{L.g_name(c).decode()}[{(sp[2*c]-t0)/1e3:.0f}-{(sp[2*c+1]-t0)/1e3:.0f}]" for c in range(lo, hi) if sp[2 * c]))
