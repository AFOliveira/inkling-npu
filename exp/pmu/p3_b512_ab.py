# reading N tokens after a real text in batches of different sizes, versions in random order; are the final states of all N tokens the same to the bit? args: VERSION:BATCH,.. tokens position [seconds 40] [profiled rounds 2]
exec(open("exp/pmu/p3_b512_lib.py").read()); rng = np.random.default_rng(); vs = [(a.split(":")[0], int(a.split(":")[1])) for a in args[0].split(",")]; N, p = int(args[1]), int(args[2]); S = float(args[3]) if len(args) > 3 else 40; R = int(args[4]) if len(args) > 4 else 2; E = {v: load(v) for v, _ in vs}; L = base.L; assert len(E) < 4; q = TX[p:p + N]
def go(e, T, keep=None):
    e.n = p; o = 0
    while o < N:
        n = min(T, N - o); e.run(q[o:o + n]); e.hi = max(e.hi, e.n + n); e.n += n; o += n
        if keep is not None: keep.append(e.XH[:n].copy())
ref = None
for v, T in vs:
    e = E[v]; at(e, p, True); k = []; go(e, T, k); k = np.concatenate(k); assert np.isfinite(k).all(), "NaN"
    if ref is None: ref = k
    else: d = np.flatnonzero((k != ref).any(1)); print(f"{v}:{T}: " + ("identical" if not len(d) else f"{len(d)} of {N} tokens DIFFER, the first is {d[0]}, by up to {np.abs(k.astype(np.float32) - ref).max():.4f}"), flush=True)
W = [[] for _ in vs]; t1 = pc() + S; r = 0
while r < 4 or pc() < t1:
    for k in rng.permutation(len(vs)):
        e = E[vs[k][0]]; e.reset(); t = pc(); go(e, vs[k][1]); t = pc() - t
        if r: W[k].append(t)
    r += 1
W = np.array(W); X = W / W[0]; n = r - 1; print(f"{N} tokens at {p}: " + "   ".join(f"{v}:{T} {np.median(w) * 1e3:.1f} ms = {np.median(w) * 1e3 / N:.3f} per token" + ("" if k == 0 else f" ({(np.median(x) - 1) * 100:+.1f}% ±{1.25 * (np.percentile(x, 75) - np.percentile(x, 25)) / 1.35 / n ** .5 * 100:.1f})") for k, ((v, T), w, x) in enumerate(zip(vs, W, X))) + f"   {n} rounds, {rd('/sys/class/drm/card1/gt_act_freq_mhz')} MHz {temp()}C", flush=True)
if R:                                                                            # how long each kernel keeps the GPU busy, overlaps counted once; the longest single run of each
    B = [{} for _ in vs]; M = [{} for _ in vs]
    for r in range(R):
        for k in rng.permutation(len(vs)):
            v, T = vs[k]; e = E[v]; e.reset(); e.n = p; o = 0
            while o < N:
                n = min(T, N - o); e.prof = 1; e.run(q[o:o + n]); e.prof = 0; e.n += n; o += n; sp = L.g_spans(); end = 0
                for a, b, c in sorted((int(sp[2 * c]), int(sp[2 * c + 1]), c) for c in range(e.first, e.end) if sp[2 * c]):
                    m = L.g_name(c).decode(); m = m.rstrip("0123456789").rstrip("_") if m[:4] in ("out4", "rows", "attn") else m; end = end or a; B[k]["(nothing)"] = B[k].get("(nothing)", 0) + max(0, a - end) / 1e6 / R; B[k][m] = B[k].get(m, 0) + max(0, b - max(a, end)) / 1e6 / R; end = max(end, b); M[k][m] = max(M[k].get(m, 0), (b - a) / 1e6)
    for m in sorted(set().union(*B), key=lambda m: -B[0].get(m, 0)):
        if max(b.get(m, 0) for b in B) > .5: print(f"  {m:12s}" + "".join(f" | {b.get(m, 0):8.2f} ms" + (f" {(b.get(m, 0) / B[0][m] - 1) * 100:+5.0f}%" if B[0].get(m) else "       ") + f" longest {x.get(m, 0):5.2f}" for b, x in zip(B, M)))
    print("  sum         " + "".join(f" | {sum(b.values()):8.2f} ms" + " " * 20 for b in B), flush=True)
