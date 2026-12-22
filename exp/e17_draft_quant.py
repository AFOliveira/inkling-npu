"""Right guesses per block for cheaper versions of the draft. argv: variant"""
import sys, numpy as np, torch; sys.path.insert(0, "ref"); import draft_ref as D
torch.set_num_threads(3); var = sys.argv[1]
def fitrow(W, b):                                                    # symmetric, one scale per row, best of a few clip ratios
    q = 2 ** (b - 1) - 1; m = W.abs().amax(1, keepdim=True); best, out = None, None
    for r in (np.linspace(.45, 1, 12) if b == 4 else (1.,)):
        s = m * r / q; w = (W / s).round().clamp(-q - 1, q) * s; e = (w - W).pow(2).sum(1, keepdim=True); out = w if out is None else torch.where(e < best, w, out); best = e if best is None else torch.minimum(e, best)
    return out
if var in ("i8", "i4", "i4mlp"):
    for k, w in D.W.items():
        if k.startswith("layers.") and w.dim() == 2: D.W[k] = fitrow(w, 4 if var == "i4" or (var == "i4mlp" and ".mlp." in k) else 8)
if var == "w2i8": D.W2 = fitrow(D.W2, 8)
nc = {"c1024": 1024, "c8192": 8192}.get(var, 0); d0 = D.draw
if nc: D.draw = lambda h, a, f: d0(h, a, f, nc)
if var == "win255": c0 = D.context; b0 = D.block; D.block = lambda a, p, kv, n=8: b0(a, p, [(k[-255:], v[-255:]) for k, v in kv], n)
r = []
for fn in ("cache/gen.npz", "cache/gen2.npz"):
    z = np.load(fn)
    for k in [f[:-4] for f in z.files if f.endswith("_ids")]: r.append(D.score(z[k + "_ids"].tolist(), int(z[k + "_np"]), torch.from_numpy(z[k + "_feat"].astype(np.float32)), int(sys.argv[2]) if len(sys.argv) > 2 else 4)[0].mean())
print(f"{var:8} pt {r[0]:.2f}  code {r[1]:.2f}  chat {r[2]:.2f}  think-pt {r[3]:.2f}  think-math {r[4]:.2f}   mean {np.mean(r):.2f}")
