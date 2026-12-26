# copies queries, distance bias, sink scores and results of the global layers out of a run over a real text. args: version (one that has e.dbg) position tokens
exec(open("exp/pmu/p3_far_lib.py").read()); p, T = int(args[1]), int(args[2]); e = far(args[0], (p + 256 + 4095) // 4096 * 4096); t0 = pc(); fill_state([e], p); q = np.load(TEXT)[p:p + T]; D = {}
for v in GL:
    e.reset(); e.n = p; e.run(q, upto=v)
    for k, (a, n) in e.dbg.items(): b = np.empty(n // 256 * T, np.uint8); L.g_copy(b.ctypes.data, a, b.nbytes); D[f"{k}{v}"] = b
np.savez(f"exp/pmu/out/p3_far_dump_{p}.npz", **D); print(f"visits {GL} at {p}, {T} tokens, {pc() - t0:.1f} s"); drop(); undo(e)
