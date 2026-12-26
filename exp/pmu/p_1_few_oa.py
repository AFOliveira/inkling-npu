# counters of several versions in one recording, the versions in random order. args: versions,.. tokens position rounds sets,..  -> exp/pmu/out/few_NAMES_TOKENS_POSITION.pkl, read by p_1_few_prof.py
import sys, importlib, pickle; sys.path.insert(0, "exp/pmu"); import oa; importlib.reload(oa); L = base.L; vs = args[0].split(","); T, p, R = map(int, args[1:4]); S = args[4].split(","); o = oa.OA(); W = 2 ** 31 * oa.NS; real = sum(json.load(open("exp/pmu/held_out.json"))["ids"], []); q = real[p:p + 256]; E = [load(v) for v in vs]; rng = np.random.default_rng()
for e in E:
    if hasattr(e, "fit"): e.fit(p + 257)
    if getattr(e, "read", 0) != p:
        e.reset()
        for i in range(0, p, 256): n = min(p, i + 256) - i; e.run(real[i:i + n]); e.commit(n)
        e.read = p
out = {}
for st in S:
    o.open(st); K = []
    with o:
        for r in range(R):
            for k in rng.permutation(len(vs)): e = E[k]; e.reset(); e.n = p; e.prof = 1; e.run(q[:T]); e.prof = 0; sp = L.g_spans(); K.append((int(k), [(int(sp[2 * c]), int(sp[2 * c + 1]), L.g_name(c).decode()) for c in range(e.first, e.end) if sp[2 * c]]))
        time.sleep(.012)
    t, d, v = o.values(); o.L.oa_close(); s = round((K[0][1][0][0] - t[0]) / W) * W; u = [j for j in range(v.shape[1]) if v[:, j].std() > 0]; out[st] = dict(t=t, d=d, v=v[:, u].astype(np.float32), k=[o.k[j] for j in u], why=o.why, K=[[(a - s, b - s, n) for a, b, n in x] for _, x in K], ver=[k for k, _ in K], lost=o.L.oa_lost())
f = f"exp/pmu/out/few_{'-'.join(vs)}_{T}_{p}.pkl"; out["versions"] = vs; pickle.dump(out, open(f, "wb")); print(f"{f}: {len(S)} sets, {R} steps of each version, reports lost {sum(x['lost'] for k, x in out.items() if k != 'versions')}  {rd('/sys/class/drm/card1/gt_act_freq_mhz')} MHz {temp()}C")
