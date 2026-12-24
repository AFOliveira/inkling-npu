# how much weight do the chosen experts have? share of the pairs below a limit, and of what they add
L = base.L; e = load("WTS"); from tokenizers import Tokenizer; tk = Tokenizer.from_file("models/src/tokenizer.json"); W = []
for x in (open("cache/long.txt").read()[4000:6000], open("/usr/lib/python3.12/tarfile.py").read()[30000:32000]):
    q = tk.encode(x).ids[:128]; e.reset(); e.run(q[:64]); e.commit(64)
    for v in range(48): e.run(q[64:128], upto=v); b = np.empty((64, 8), np.float32); L.g_copy(b.ctypes.data, e.WTa, b.nbytes); W.append(b / 8)
W = np.array(W); assert abs(W.sum(-1) - 1).max() < 1e-3; S = np.sort(W, -1)
print("mean share by rank, smallest first:", S.mean((0, 1)).round(4)); print("by rank, 10% quantile:", np.quantile(S.reshape(-1, 8), .1, 0).round(4))
for t in (.01, .02, .03, .04, .05, .06, .08): print(f"below {t}: {np.mean(W < t)*100:.1f}% of the pairs, {(W * (W < t)).sum() / W.sum()*100:.2f}% of the weight")
