# do the report clock and the kernels' clock agree? args: version tokens position set
import sys, importlib; sys.path.insert(0, "exp/pmu"); import oa; importlib.reload(oa)
L = base.L; e = load(args[0]); T, p, st = int(args[1]), int(args[2]), args[3]; q = (ids * 3)[:256]; o = oa.OA(); e.reset(); e.n = p; e.run(q[:T]); o.open(st); K = []
for r in range(4): e.n = p; e.prof = 1; e.run(q[:T]); e.prof = 0; sp = L.g_spans(); K.append([(int(sp[2 * c]), int(sp[2 * c + 1]), L.g_name(c).decode()) for c in range(e.first, e.end) if sp[2 * c]])
time.sleep(.02); t, d, v = o.values(); o.L.oa_close(); W = 2 ** 31 * oa.NS; a0 = K[0][0][0]; s = round((a0 - t[0]) / W) * W; print(len(t), "intervals, lost", o.L.oa_lost(), " first kernel", (a0 - s - t[0]) / 1e6, "ms after the first report; last kernel ends", (K[-1][-1][1] - s - t[-1]) / 1e6, "ms after the last")
j = [k[0] for k in o.k].index("XveThreadOccupancy"); import pickle; pickle.dump((t, d, v, o.k, K, s, o.why), open("exp/pmu/out/try54.pkl", "wb"))
