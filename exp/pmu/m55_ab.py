# the common test of a change: time of versions in random order after a real text, and whether results stay the same to the bit. args: versions,.. (at most 3, the first is the reference) tokens,.. [position 1500] [seconds 40]
rng = np.random.default_rng(); vs = args[0].split(","); Ts = list(map(int, args[1].split(","))); p = int(args[2]) if len(args) > 2 else 1500; S = float(args[3]) if len(args) > 3 else 40; assert len(vs) < 4; real = sum(json.load(open("exp/pmu/held_out.json"))["ids"], []); assert p + 256 <= len(real); E = [load(v) for v in vs]
for e in E:
    if hasattr(e, "fit"): e.fit(p + 257)
    if getattr(e, "read", 0) != p:
        e.reset()
        for i in range(0, p, 256): n = min(p, i + 256) - i; e.run(real[i:i + n]); e.commit(n)
        e.read = p
q = real[p:p + 256]
def head(e, k): e.head(0, k); return e.LG[:k, :200058].copy()
def logits(e, T):
    """of the first 8 tokens after the text, read in batches of T"""
    e.reset(); e.n = p
    if T >= 8: e.run(q[:T]); return head(e, 8)
    out = []
    for i in range(0, 8, T): e.run(q[i:i + T]); out.append(head(e, T)); e.n += T
    return np.concatenate(out)[:8]
ref = {v: logits(e, 1) for v, e in zip(vs, E)}
for v, e in zip(vs, E):
    bad = [T for T in dict.fromkeys([2, 4, 8, 16, 64, 256] + [t for t in Ts if t not in (3, 5, 6, 7)]) if not np.array_equal(logits(e, T), ref[v])]; d = np.abs(ref[v].astype(np.float32) - ref[vs[0]]).max(); kl = float(np.mean([(np.exp(ls(a)) * (ls(a) - ls(b))).sum() for a, b in zip(ref[vs[0]], ref[v])]))
    print(f"{v}: " + ("same results for all batch sizes" if not bad else f"DIFFERENT RESULTS for batches of {bad}") + ("" if v == vs[0] else ", identical to " + vs[0] if d == 0 else f", differs from {vs[0]} by up to {d:.3f}, KL {kl:.5f}"), flush=True)
for T in Ts:
    W = [[] for _ in vs]; t1 = pc() + S / len(Ts); r = 0
    while r < 5 or pc() < t1:
        for k in rng.permutation(len(vs)):
            e = E[k]; e.reset(); e.n = p; t = pc(); e.run(q[:T]); t = pc() - t
            if r: W[k].append(t)
        r += 1
    W = np.array(W); X = W / W[0]; n = r - 1; print(f"T={T:3d} at {p}: " + "   ".join(f"{v} {np.median(w)*1e3:.2f} ms" + ("" if k == 0 else f" ({(np.median(x)-1)*100:+.1f}% ±{1.25*(np.percentile(x, 75)-np.percentile(x, 25))/1.35/n**.5*100:.1f})") for k, (v, w, x) in enumerate(zip(vs, W, X))) + f"   {n} rounds, {rd('/sys/class/drm/card1/gt_act_freq_mhz')} MHz {temp()}C", flush=True)
