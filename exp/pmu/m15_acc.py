# accuracy against the original (unquantised) weights, 250 mixed tokens. args: versions
ex = np.load("cache/exact_logits.npy", mmap_mode="r"); N = min(len(ids), len(ex)); lse = lambda x: x - np.logaddexp.reduce(x); cap = lambda x: np.tanh(x / 30) * 30
if "exl" not in made: pass
P = [lse(np.asarray(ex[i], np.float64)) for i in range(N)]
for v in args:
    e = load(v); e.reset(); K, A, S = [], [], []
    for i in range(0, N, 8):
        y = np.array(e.check(ids[i:i + 8])); e.commit(len(y))
        for j in range(len(y)):
            if i + j >= N: break
            q, p = lse(cap(y[j].astype(np.float64))), P[i + j]; K.append((np.exp(p) * (p - q)).sum()); A.append(q.argmax() == p.argmax()); S.append(-q[ids[i + j + 1]] if i + j + 1 < N else 0)
    print(f"{v:14s} {len(K)} tokens: KL to the original mean {np.mean(K):.5f} median {np.median(K):.5f} max {max(K):.3f}, same top token {np.mean(A)*100:.1f}%, NLL {np.mean(S[:-1]):.4f} (original {-np.mean([P[i][ids[i+1]] for i in range(N-1)]):.4f})")
