"""The checkpoint's DSpark draft in plain fp32 PyTorch, scored on recorded greedy generations: how many of its 7 guesses are right, and how many experts T tokens share."""
import sys, json, numpy as np, torch, torch.nn.functional as F
from safetensors import safe_open
torch.set_num_threads(6); H = 2304; f = safe_open("models/src/mtp.safetensors", "pt"); W = {k: f.get_tensor(k).float() for k in f.keys()}
idx = json.load(open("models/i4cw/rest.json")); emb = np.memmap("models/i4cw/rest.bin", np.float16, "r", offset=idx["emb"][0], shape=tuple(idx["emb"][2]))
rd = lambda k, t: torch.from_numpy(np.fromfile("models/i4cw/rest.bin", t, int(np.prod(idx[k][2])), offset=idx[k][0]).reshape(idx[k][2]).astype(np.float32))
Wu = rd("Wu", np.int8) * rd("Wu.s", np.float16).reshape(-1, 1); hw, hb = W["markov_head.hidden_out.weight"], W["markov_head.hidden_out.bias"]; W2 = Wu @ hw; W2b = Wu @ hb
rms = lambda x, w: x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt() * w; A = torch.softmax(W["fuse_weight"], -1)
def rope(x, pos):                                                    # x [n, heads, 128], consecutive-pairs (NORM) or half-split (NEOX) set by MODE
    fr = pos[:, None].float() * 1e6 ** (-torch.arange(0, 64).float() / 64); c, s = fr.cos()[:, None], fr.sin()[:, None]
    if MODE == "neox": a, b = x[..., :64], x[..., 64:]; return torch.cat([a * c - b * s, b * c + a * s], -1)
    a, b = x[..., 0::2], x[..., 1::2]; return torch.stack([a * c - b * s, b * c + a * s], -1).flatten(-2)
MODE = "neox"
def context(feat, pos):                                              # feat [n, 4, H] -> per layer K, V and the rnn context
    kv = []
    for l in range(3):
        p = f"layers.{l}."; x = rms(torch.einsum("t,ntd->nd", A[l], feat), W[p + "dflare_norm.weight"]); k = rms((x @ W[p + "self_attn.k_proj_ctx.weight"].T).view(-1, 8, 128), W[p + "self_attn.k_norm_ctx.weight"]); kv.append((rope(k, pos), (x @ W[p + "self_attn.v_proj_ctx.weight"].T).view(-1, 8, 128)))
    return kv, rms(torch.einsum("t,ntd->nd", A[3], feat), W["markov_head.dflare_norm.weight"])
def block(anchor, pos0, kv, n=8):                                    # hidden states of [anchor, mask x 7]
    x = torch.cat([torch.from_numpy(np.array(emb[anchor], np.float32))[None], W["mask_embed"][None].expand(n - 1, -1)]); pos = torch.arange(pos0, pos0 + n)
    for l in range(3):
        p = f"layers.{l}."; y = rms(x, W[p + "input_layernorm.weight"]); pr = lambda q, h: (y @ W[p + f"self_attn.{q}_proj.weight"].T).view(n, h, 128)
        q = rope(rms(pr("q", 24), W[p + "self_attn.q_norm.weight"]), pos); k = rope(rms(pr("k", 8), W[p + "self_attn.k_norm.weight"]), pos); v = pr("v", 8); K, V = torch.cat([kv[l][0], k]).repeat_interleave(3, 1), torch.cat([kv[l][1], v]).repeat_interleave(3, 1)
        a = torch.softmax(torch.einsum("qhd,khd->hqk", q, K) * 128 ** -.5, -1); x = x + torch.einsum("hqk,khd->qhd", a, V).reshape(n, -1) @ W[p + "self_attn.o_proj.weight"].T
        y = rms(x, W[p + "post_attention_layernorm.weight"]); x = x + (F.silu(y @ W[p + "mlp.gate_proj.weight"].T) * (y @ W[p + "mlp.up_proj.weight"].T)) @ W[p + "mlp.down_proj.weight"].T
    return rms(x, W["norm.weight"])
def draw(h, anchor, frnn, ncand=0):                                  # greedy chain through the recurrent head; ncand > 0: only the ncand best base candidates get the bias
    base = h @ Wu.T; st = torch.zeros(256); prev, out, conf = anchor, [], []
    for i in range(1, len(h)):
        j = W["markov_head.rnn_proj.weight"] @ torch.cat([st, W["markov_head.markov_w1.weight"][prev], h[i], frnn]) + W["markov_head.rnn_proj.bias"]; g, c, m = j.split(256); g = g.sigmoid(); st = g * st + (1 - g) * c.tanh(); m = m.tanh()
        if ncand: ids = base[i].topk(ncand).indices; col = base[i][ids] + W2[ids] @ m + W2b[ids]; k = int(col.argmax()); prev = int(ids[k])
        else: col = base[i] + W2 @ m + W2b; prev = k = int(col.argmax())
        out.append(prev); conf.append(float(torch.softmax(torch.tanh(col / 30) * 30, -1)[k]))
    return out, conf
def score(ids, n0, feat, step=1, n=8):
    kv, fr = context(feat, torch.arange(len(feat))); L, C = [], []
    for p in range(n0, len(ids) - 8, step):                            # anchor = ids[p]; features known for tokens < p
        d, cf = draw(block(ids[p], p, [(a[:p], b[:p]) for a, b in kv], n), ids[p], fr[p - 1]); ok = [a == b for a, b in zip(d, ids[p + 1:p + 8])]; L.append(ok.index(False) if False in ok else len(ok)); C.append(cf)
    return np.array(L), np.array(C)
if __name__ == "__main__":
    z = np.load(sys.argv[1])
    for k in [f[:-4] for f in z.files if f.endswith("_ids")]:
        L, C = score(z[k + "_ids"].tolist(), int(z[k + "_np"]), torch.from_numpy(z[k + "_feat"].astype(np.float32)), 2); ex = z[k + "_exp"]
        print(f"{k:10} accepted mean {L.mean():.2f}  first right {np.mean(L > 0):.2f}  histogram {np.bincount(L, minlength=8).tolist()}  experts/visit", {T: round(float(np.mean([len(np.unique(ex[a:a + T, v])) for a in range(0, len(ex) - T, 5) for v in range(48)])), 1) for T in (1, 2, 4, 6, 8)}, flush=True)
