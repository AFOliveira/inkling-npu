# 1. are the logits of 64 tokens the same whether they go through in batches of 1, 2, 5, 8 or 32 (and the 60 before them too)? 2. loss per token on the text against src. args: versions,..
P = [i for i in ids]; LOSS = {}
for v in args[0].split(","):
    e = load(v); out = {}
    for b, pre in ((1, 60), (2, 60), (5, 60), (8, 60), (32, 60), (8, 7), (1, 1)):
        e.reset(); [e.forward(P[i:min(i + pre, 60)], False) for i in range(0, 60, pre)]; y = []
        for i in range(60, 124, b): q = P[i:min(i + b, 124)]; y.append(e.check(q).copy()); e.commit(len(q))
        out[b, pre] = np.concatenate(y)
    r = out[1, 60]; print(f"{v}: batches of 1 against " + ", ".join(f"{b} (text before in {p}s): {'identical' if (y == r).all() else 'largest difference %.3f in %d of 64 rows' % (np.abs(y.astype(np.float32) - r).max(), (y != r).any(1).sum())}" for (b, p), y in out.items() if (b, p) != (1, 60)), flush=True)
    e.reset(); n = min(len(P) - 1, 1536); L_ = []
    for i in range(0, n, 32):
        q = P[i:min(i + 32, n)]; y = e.check(q); L_ += [-ls(y[j])[P[i + j + 1]] for j in range(len(q))]; e.commit(len(q))
    LOSS[v] = np.array(L_); d = LOSS[v] - next(iter(LOSS.values())); print(f"   loss over {n} tokens {LOSS[v].mean():.4f}, against {next(iter(LOSS))} {d.mean():+.5f} ±{d.std()/n**.5:.5f}", flush=True)
