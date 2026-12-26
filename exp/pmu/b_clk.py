# when do the threads of the fused kernel start, change to `down` and end? the step is stopped after visit v, so that the times are those of its kernel
e = load("B_clk"); L = base.L; e.reset(); e.prefill((ids * 40)[:1500]); q = ids[:1]; a = np.zeros(4096, np.uint32); Q = []
for v in (2, 9, 20, 25, 33, 40):
    for r in range(6):
        e.prof = 1; e.run(q, v); e.prof = 0; sp = L.g_spans(); us = [(sp[2 * c + 1] - sp[2 * c]) / 1e3 for c in range(e.first, e.vis[v][1]) if sp[2 * c] and L.g_name(c) == b"ex1"][-1]
        L.g_copy(a.ctypes.data, e.CK, a.nbytes); x = a.reshape(1024, 4)[:, :3].astype(np.int64); x -= x[:, 0].min()
        if r: Q.append([us, *np.percentile(x[:, 0], [50, 95, 100]), *np.percentile(x[:, 1], [0, 50, 100]), *np.percentile(x[:, 2], [0, 5, 50, 95, 100])])
m = np.median(np.array(Q, float), 0); k = m[0] / m[-1]; print(f"kernel {m[0]:.0f} us = {m[-1]:.0f} ticks; if all threads share one clock, in us: started: half {m[1]*k:.0f}, 95% {m[2]*k:.0f}, all {m[3]*k:.0f}; changing to down: first {m[4]*k:.0f}, half {m[5]*k:.0f}, last {m[6]*k:.0f}; ended: first {m[7]*k:.0f}, 5% {m[8]*k:.0f}, half {m[9]*k:.0f}, 95% {m[10]*k:.0f}, last {m[11]*k:.0f}")
