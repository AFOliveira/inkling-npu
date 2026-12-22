import sys, numpy as np; sys.path.insert(0, "src")
if sys.argv[1] == "npu":
    from runtime import Engine
    z = np.load("cache/gen.npz"); e = Engine("models/i4cw"); d = e.draft; o = {}
    for k in ("code",):
        ids, n0, feat = z[k + "_ids"].tolist(), int(z[k + "_np"]), z[k + "_feat"].astype(np.float32); d.reset(); d.add(feat[:n0], 0)
        for p in range(n0, n0 + 20):
            out, c = d.guess(ids[p], lambda i, v: (int(i[0]), None), lambda c: False); r, b = d.req[d.C]; o[f"h{p}"] = b["h"].copy(); o[f"t{p}"] = np.array([a for a, _ in out]); o[f"l{p}"] = e.head8[1][2][1:3].copy(); o[f"ctx{p}"] = d.ctx.copy()
            if p == n0: o["K"] = np.stack([x[0].data[:, :n0].copy() for x in d.kv]); o["V"] = np.stack([x[1].data[:, :n0].copy() for x in d.kv])
            d.add(feat[p:p + 1], p)
    np.savez("cache/dcmp.npz", **o)
else:
    sys.path.insert(0, "ref"); import torch, draft_ref as D
    z, o = np.load("cache/gen.npz"), np.load("cache/dcmp.npz"); k = "code"; ids, n0, feat = z[k + "_ids"].tolist(), int(z[k + "_np"]), torch.from_numpy(z[k + "_feat"].astype(np.float32)); kv, fr = D.context(feat, torch.arange(len(feat))); er = lambda a, b: round(float(np.linalg.norm(a - b) / np.linalg.norm(b)), 3)
    print("context keys", [er(o["K"][l].astype(np.float32), kv[l][0][:n0].transpose(0, 1).numpy()) for l in range(3)], "values", [er(o["V"][l].astype(np.float32), kv[l][1][:n0].transpose(0, 1).numpy()) for l in range(3)])
    for p in range(n0, n0 + 20, 3): h = D.block(ids[p], p, [(a[:p], b[:p]) for a, b in kv]); t, _ = D.draw(h, ids[p], fr[p - 1]); print(p, "states per slot", [er(o[f"h{p}"][i].astype(np.float32), h[i].numpy()) for i in range(8)], "ctx", er(o[f"ctx{p}"], fr[p - 1].numpy()), "logits", er(o[f"l{p}"].astype(np.float32), (h[1:3] @ D.Wu.T).numpy()), "tokens", o[f"t{p}"].tolist(), t)
