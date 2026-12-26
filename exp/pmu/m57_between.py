# reading a prompt: how long the GPU has nothing to do between two batches of 256, and what mark() costs. args: version [batches 6]
v = args[0]; R = int(args[1]) if len(args) > 1 else 6; e = load(v); L = base.L; real = sum(json.load(open("exp/pmu/held_out.json"))["ids"], []); e.reset(); e.fit(4096) if hasattr(e, "fit") else None; MT_ = e.BATCH
def go(k, want=False): e.forward(real[e.n:e.n + k], want)
go(MT_); go(MT_); w, sp, mk, bits = [], [], [], {}
n0 = e.n; t = pc()
for i in range(R): go(MT_)
wall = (pc() - t) / R; e.n = n0; e.prof = 1; g = []
for i in range(R):
    go(MT_); s = L.g_spans(); k = [(s[2 * c], s[2 * c + 1]) for c in range(e.first, e.end) if s[2 * c]]; g.append((max(b for a, b in k) - min(a for a, b in k)) / 1e6)
e.prof = 0; e.n = n0; tm = []
for i in range(5): e.marks = {}; e.n = n0 + 256 * i; t = pc(); e.mark(); tm.append(pc() - t)
import cProfile, pstats, io; pr = cProfile.Profile(); e.n = n0; pr.enable()
for i in range(R): go(MT_)
pr.disable(); b = io.StringIO(); pstats.Stats(pr, stream=b).sort_stats("tottime").print_stats(7)
print(f"{v}: a batch of {MT_} takes {wall*1e3:.1f} ms with everything around it, the GPU works for {np.median(g):.1f} ms of it; mark() takes {np.median(tm)*1e3:.1f} ms   {rd('/sys/class/drm/card1/gt_act_freq_mhz')} MHz {temp()}C"); print("\n".join(l[:150] for l in b.getvalue().splitlines()[6:18]))
