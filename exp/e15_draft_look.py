import sys; sys.path.insert(0, "ref"); import draft_ref as D, numpy as np, torch
from tokenizers import Tokenizer
T = Tokenizer.from_file("models/src/tokenizer.json"); z = np.load("cache/gen.npz")
for k in ("pt", "chat"):
    ids, n0, feat = z[k + "_ids"].tolist(), int(z[k + "_np"]), torch.from_numpy(z[k + "_feat"]); print("feature rms", feat.pow(2).mean((0, 2)).sqrt().numpy().round(2))
    def first(feat, eps=False, off=0, step=1, show=0):
        kv, fr = D.context(feat, torch.arange(len(feat))); r = []; nl = []
        for p in range(n0, len(ids) - 8, step):
            h = D.block(ids[p], p, [(a[:p + off], b[:p + off]) for a, b in kv]); d, _ = D.draw(h, ids[p], fr[p - 1 + off]); r.append(d[0] == ids[p + 1])
            if show and len(r) <= show: print("   after", repr(T.decode(ids[max(0, p - 5):p + 1])), "| draft", repr(T.decode(d)), "| actual", repr(T.decode(ids[p + 1:p + 8])))
        return round(float(np.mean(r)), 2)
    print(k, "first guess right:", first(feat, show=14)); 
    for i in range(4): f2 = feat.clone(); f2[:, i] = 0; print("   without feature", i, first(f2, step=3), end="")
    print("   shifted by one token (features of the anchor too)", first(torch.cat([feat[1:], feat[-1:]]), step=3), "baseline same step", first(feat, step=3), flush=True)
