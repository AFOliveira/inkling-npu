# loss per token on the held-out texts (exp/pmu/held_out.json), versions in turns per text. args: versions,.. part parts; saves exp/pmu/out/a_loss_VERSION_PART.npz
import json; H = json.load(open("exp/pmu/held_out.json")); vs = args[0].split(","); part, parts = int(args[1]), int(args[2]); O = {v: [] for v in vs}; t0 = pc(); done = 0
E = [load(v) for v in vs]
for i, (q, g) in enumerate(zip(H["ids"], H["group"])):
    if i % parts != part or pc() - t0 > 140: continue
    done += 1
    for v, e in zip(vs, E):
        e.reset()
        for i in range(0, len(q) - 1, 64):
            t = np.array(q[i + 1:i + 65]); n = len(t); e.run(q[i:i + n])
            for k in range(0, n, 8): m = min(8, n - k); e.head(k, m); x = np.tanh(e.LG[:m, :200058].astype(np.float32) / 30) * 30; c = x.max(-1); O[v] += zip(c + np.log(np.exp(x - c[:, None]).sum(-1)) - x[np.arange(m), t[k:k + m]], x.argmax(-1), t[k:k + m], [g] * m)
            e.commit(n)
for v in vs: np.save(f"exp/pmu/out/a_loss_{v}_{part}.npy", np.array(O[v], np.float64))
a = np.array(O[vs[0]])
for v in vs[1:]: d = np.array(O[v])[:, 0] - a[:, 0]; print(f"part {part}: {done} texts, {len(d)} tokens, loss {a[:, 0].mean():.4f}, {v} {d.mean():+.5f} ±{d.std()/len(d)**.5:.5f}, {pc()-t0:.0f} s")
