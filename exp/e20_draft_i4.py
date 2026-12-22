import sys, numpy as np, torch; sys.path.insert(0, "ref"); import draft_ref as D
torch.set_num_threads(5); q = np.load("models/i4cw/draft.npz"); M = dict(q="self_attn.q_proj", k="self_attn.k_proj", v="self_attn.v_proj", o="self_attn.o_proj", kc="self_attn.k_proj_ctx", vc="self_attn.v_proj_ctx", gt="mlp.gate_proj", up="mlp.up_proj", dn="mlp.down_proj")
for l in range(3):
    for a, b in M.items():
        n = f"layers.{l}.{b}.weight"; c = q[f"{l}.{a}"]; w = np.stack([c & 15, c >> 4], 1).reshape(-1).astype(np.int8); w = np.where(w > 7, w - 16, w).reshape(D.W[n].shape) * q[f"{l}.{a}.s"].astype(np.float32); e = np.linalg.norm(w - D.W[n].numpy()) / np.linalg.norm(D.W[n].numpy()); D.W[n] = torch.from_numpy(w.astype(np.float32))
        if l == 0: print(a, f"{e:.3f}", end=" ")
z, o = np.load("cache/gen.npz"), np.load("cache/dcmp.npz"); k = "code"; ids, n0, feat = z[k + "_ids"].tolist(), int(z[k + "_np"]), torch.from_numpy(z[k + "_feat"].astype(np.float32)); kv, fr = D.context(feat, torch.arange(len(feat))); er = lambda a, b: round(float(np.linalg.norm(a - b) / np.linalg.norm(b)), 3)
print("\nsame weights: context keys", [er(o["K"][l].astype(np.float32), kv[l][0][:n0].transpose(0, 1).numpy()) for l in range(3)], "values", [er(o["V"][l].astype(np.float32), kv[l][1][:n0].transpose(0, 1).numpy()) for l in range(3)])
for p in range(n0, n0 + 20, 5): h = D.block(ids[p], p, [(a[:p], b[:p]) for a, b in kv]); print(p, "states per slot", [er(o[f"h{p}"][i].astype(np.float32), h[i].numpy()) for i in range(8)])
for fn, k in (("cache/gen.npz", "code"), ("cache/gen2.npz", "thinkmath")): z = np.load(fn); print(k, "right guesses, these INT4 weights in fp32:", round(D.score(z[k + "_ids"].tolist(), int(z[k + "_np"]), torch.from_numpy(z[k + "_feat"].astype(np.float32)), 4)[0].mean(), 2), flush=True)
