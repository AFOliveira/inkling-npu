# one layer visit as a chain, us: for every kernel the pause before it, how long it alone keeps the GPU busy (overlaps count for the one that began first) and its own length. Mean over visits of a kind and rounds. args: versions,.. tokens,.. [position 1500] [rounds 20]
vs, Ts = args[0].split(","), list(map(int, args[1].split(","))); p = int(args[2]) if len(args) > 2 else 1500; R = int(args[3]) if len(args) > 3 else 20; L = base.L; real = sum(json.load(open("exp/pmu/held_out.json"))["ids"], []); q = real[p:p + 256]
for v in vs:
    e = load(v)
    if hasattr(e, "fit"): e.fit(p + 257)
    if getattr(e, "read", 0) != p:
        e.reset()
        for i in range(0, p, 256): n = min(p, i + 256) - i; e.run(real[i:i + n]); e.commit(n)
        e.read = p
    for T in Ts:
        A = {}; tot = []; order = {}
        for r in range(R + 1):
            e.reset(); e.n = p; e.prof = 1; e.run(q[:T]); e.prof = 0; sp = L.g_spans(); k = [(int(sp[2 * c]), int(sp[2 * c + 1]), L.g_name(c).decode(), c) for c in range(e.first, e.end) if sp[2 * c]]
            if not r: continue
            k.sort(); tot.append((max(x[1] for x in k) - k[0][0]) / 1e6); end = k[0][0]; seen = {}
            for a, b, n, c in k:
                vi = next((i for i, (x, y) in enumerate(e.vis) if x <= c < y), -1); kind = "start/end" if vi < 0 else "loop" if 18 <= vi < 42 and vi % 6 != 5 else "loop, global" if 18 <= vi < 42 else "other" if vi % 6 != 5 else "other, global"
                m = seen[vi, n] = seen.get((vi, n), 0) + 1; d = A.setdefault(kind, {}).setdefault((n, m), [0, 0, 0, 0, 0]); d[0] += 1; d[1] += max(0, a - end) / 1e3; d[2] += max(0, b - max(a, end)) / 1e3; d[3] += (b - a) / 1e3; d[4] += c; end = max(end, b)
        print(f"== {v} T={T} at {p}: {np.median(tot):.2f} ms, {rd('/sys/class/drm/card1/gt_act_freq_mhz')} MHz {temp()}C")
        for kind in ("loop", "loop, global", "other", "other, global", "start/end"):
            D = A.get(kind, {}); print(f"  {kind}: {sum(d[1] + d[2] for d in D.values()) / max(d[0] for d in D.values()):.0f} us  " + "  ".join(f"{n}{'' if m == 1 else chr(39)} {d[1]/d[0]:.1f}+{d[2]/d[0]:.1f}" + (f"({d[3]/d[0]:.1f})" if abs(d[3] - d[2]) > .3 * d[0] else "") for (n, m), d in sorted(D.items(), key=lambda x: x[1][4] / x[1][0])), flush=True)
