import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, numpy as np; sys.path.insert(0, "src"); from gpu import GpuEngine
e = GpuEngine("models/i4cw", opts=" ".join(sys.argv[1:])); z = np.load("cache/trace.npz"); ids, ref = z["ids"].tolist(), z["logits"]; ls = lambda x: x - np.logaddexp.reduce(x.astype(np.float64)); pc = time.perf_counter
e.warm(); e.prefill(ids[:40]); [e.forward([t]) for t in ids[40:44]]; f = lambda: open("/sys/class/drm/card1/gt_act_freq_mhz").read().strip()
for n in (1, 4, 8, 64):
    k = 12 if n < 64 else 4; e.prof = 0; t = []; fr = []
    for i in range(k): a = pc(); e.run(ids[44:44 + n]); t.append(pc() - a); fr.append(f())
    e.prof = 1; e.times(); [e.run(ids[44:44 + n]) for _ in range(k)]; T = e.times(); print(f"T={n}: {np.median(t)*1e3:.1f} ms (best {min(t)*1e3:.1f}), GPU MHz {fr[k//2]}, kernels {sum(T.values())/k:.1f} ms:", {a: round(b / k, 2) for a, b in T.items()}, flush=True)
for n in (1, 8): e.run(ids[44:44 + n]); t = []; [(a := pc(), e.head(), t.append(pc() - a)) for _ in range(8)]; print(f"output layer, {n} tokens: {np.median(t)*1e3:.1f} ms")
e.prof = 0; K, A = [], []
for i in range(44, 74): q, p = ls(e.forward([ids[i]])), ls(ref[i]); K.append((np.exp(p) * (p - q)).sum()); A.append(q.argmax() == p.argmax())
print(f"30 tokens against the reference: KL {np.mean(K):.4f} max {max(K):.4f} top1 {np.mean(A):.2f}")
