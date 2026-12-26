# reads the long real text (out/p3_far_ids.npy) with one version and saves the state at chosen positions; stops in time and goes on in the next turn. args: version from to [seconds 125]
exec(open("exp/pmu/p3_far_lib.py").read()); a, b = int(args[1]), int(args[2]); S = float(args[3]) if len(args) > 3 else 125; t0 = pc(); q = np.load(TEXT); e = far(args[0], (b + 256 + 4095) // 4096 * 4096)
if a: fill_state([e], a)
else: e.reset()
FAR["has"] = None; print(f"ready after {pc() - t0:.1f} s, {mem():.1f} GB free"); t1 = pc(); w = []; e.time["gpu"] = 0
while e.n < b and pc() - t0 < S: t = pc(); n = min(256, b - e.n); e.run(q[e.n:e.n + n]); e.commit(n); w.append(pc() - t)
p = e.n; print(f"read {a}..{p} in {pc() - t1:.0f} s ({(p - a) / (pc() - t1):.0f} tok/s); last batches {np.median(w[-8:]) * 1e3:.0f} ms, {rd('/sys/class/drm/card1/gt_act_freq_mhz')} MHz {temp()}C"); e.n = p; save_state(e, p); print(f"saved {ST(p)} after {pc() - t0:.0f} s"); drop(); undo(e)
