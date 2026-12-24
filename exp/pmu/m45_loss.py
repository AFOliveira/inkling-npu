# loss per token of the engine in the current folder on fixed held-out texts (exp/pmu/held_out.json). args: output file; or: compare FILE FILE
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"; import sys, json, time, numpy as np; sys.path[:0] = ["src", "exp"]
if sys.argv[1] == "compare":
    a, b = (np.load(f) for f in sys.argv[2:4]); d = b["loss"] - a["loss"]; n = len(d); g = a["group"]; print(f"{n} tokens: loss {a['loss'].mean():.4f} -> {b['loss'].mean():.4f}, change {d.mean():+.4f} ±{d.std() / n ** .5:.4f}; same most likely token {np.mean(a['top'] == b['top'])*100:.1f}%; right most likely token {np.mean(a['top'] == a['next'])*100:.1f}% -> {np.mean(b['top'] == b['next'])*100:.1f}%")
    for i, name in enumerate(json.load(open("exp/pmu/held_out.json"))["names"]): m = g == i; print(f"  {name:12s} {m.sum():5d} tokens  {a['loss'][m].mean():.4f} -> {b['loss'][m].mean():.4f}  {d[m].mean():+.4f} ±{d[m].std() / m.sum() ** .5:.4f}")
    sys.exit()
from gpu import open_engine; H = json.load(open("exp/pmu/held_out.json")); e = open_engine("models/i4cw", verbose=False); O = {k: [] for k in ("loss", "top", "next", "group")}
for q, g in zip(H["ids"], H["group"]):
    e.reset()
    for i in range(0, len(q) - 1, 64):
        t = np.array(q[i + 1:i + 65]); n = len(t); e.run(q[i:i + n])
        for k in range(0, n, 8): m = min(8, n - k); e.head(k, m); x = np.tanh(e.LG[:m, :200058].astype(np.float32) / 30) * 30; u = t[k:k + m]; c = x.max(-1); O["loss"] += list(c + np.log(np.exp(x - c[:, None]).sum(-1)) - x[np.arange(m), u]); O["top"] += list(x.argmax(-1)); O["next"] += list(u); O["group"] += [g] * m
        e.commit(n)
np.savez(sys.argv[1], **{k: np.array(v) for k, v in O.items()}); print(len(O["loss"]), "tokens, loss", np.mean(O["loss"]))
