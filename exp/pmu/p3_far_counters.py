# like m54_counters.py, at far positions. args: version tokens,.. position [rounds] [sets,..|-] [r: random caches]
import sys, importlib, pickle; sys.path.insert(0, "exp/pmu"); import oa; importlib.reload(oa); exec(open("exp/pmu/p3_far_lib.py").read()); p = int(args[2]); R = int(args[3]) if len(args) > 3 else 1; o = oa.OA(); W = 2 ** 31 * oa.NS; e = far(args[0], (p + 256 + 4095) // 4096 * 4096)
S = args[4].split(",") if len(args) > 4 and args[4] != "-" else "ComputeBasic Ext1 Ext4 Ext6 Ext13 Ext15 Ext21 Ext23 Ext173 Ext174 Ext175 Ext176 Ext183 Ext8 Ext500 Ext1005 Ext229 Ext116".split(); q = np.load(TEXT)[p:p + 256]
if len(args) > 5: fill_random([e])
else: fill_state([e], p)
for T in map(int, args[1].split(",")):
    out = {}; e.reset(); e.n = p; e.run(q[:T]); t0 = pc()
    for st in S:
        o.open(st); K = []
        with o:
            for r in range(R): e.reset(); e.n = p; e.prof = 1; e.run(q[:T]); e.prof = 0; sp = L.g_spans(); K.append([(int(sp[2 * c]), int(sp[2 * c + 1]), L.g_name(c).decode()) for c in range(e.first, e.end) if sp[2 * c]])
            time.sleep(.012)
        t, d, v = o.values(); o.L.oa_close(); s = round((K[0][0][0] - t[0]) / W) * W; u = [j for j in range(v.shape[1]) if v[:, j].std() > 0]; out[st] = dict(t=t, d=d, v=v[:, u].astype(np.float32), k=[o.k[j] for j in u], why=o.why, K=[[(a - s, b - s, n) for a, b, n in x] for x in K], lost=o.L.oa_lost())
    f = f"exp/pmu/out/oa_{args[0]}_{T}_{p}.pkl"; pickle.dump(out, open(f, "wb")); print(f"{f}: {len(S)} sets, {R} steps each, {pc() - t0:.1f} s, reports lost {sum(x['lost'] for x in out.values())}  {rd('/sys/class/drm/card1/gt_act_freq_mhz')} MHz {temp()}C")
drop(); undo(e)
