# how long does a small kernel take when nothing else runs between its calls (code and data warm) against the same calls inside a step? us per call. args: version tokens,.. [position]
v = args[0]; p = int(args[2]) if len(args) > 2 else 1500; L = base.L; real = sum(json.load(open("exp/pmu/held_out.json"))["ids"], []); q = real[p:p + 256]; e = load(v)
if hasattr(e, "fit"): e.fit(p + 257)
if getattr(e, "read", 0) != p:
    e.reset()
    for i in range(0, p, 256): n = min(p, i + 256) - i; e.run(real[i:i + n]); e.commit(n)
    e.read = p
def go(T, R=6):
    D = {}
    for r in range(R):
        e.reset(); e.n = p; e.prof = 1; e.run(q[:T]); e.prof = 0; sp = L.g_spans()
        if r: [D.setdefault(L.g_name(c).decode(), []).append((int(sp[2 * c + 1]) - int(sp[2 * c])) / 1e3) for c in range(e.first, e.end) if sp[2 * c]]
    return {k: np.median(x) for k, x in D.items()}, {k: len(x) // (R - 1) for k, x in D.items()}
names = list(dict.fromkeys(L.g_name(c).decode() for c in range(e.first, e.end)))
try:
    for T in map(int, args[1].split(",")):
        A, N = go(T); B = {}
        for k in A:
            [L.g_skip(n.encode(), e.first, e.end, int(n != k)) for n in names]; B[k] = go(T)[0][k]
        [L.g_skip(n.encode(), e.first, e.end, 0) for n in names]; print(f"{v} T={T} at {p}, us per call in the step -> alone (calls): " + "  ".join(f"{k} {A[k]:.1f}->{B[k]:.1f} ({N[k]})" for k in A) + f"   {rd('/sys/class/drm/card1/gt_act_freq_mhz')} MHz {temp()}C", flush=True)
finally: [L.g_skip(n.encode(), e.first, e.end, 0) for n in names]; e.read = 0
