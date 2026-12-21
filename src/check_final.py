"""NPU vs the ORIGINAL checkpoint weights (official code, fp32) over the mixed test text; decode speed and CPU use."""
import sys, time, resource, numpy as np; sys.path.insert(0, "src"); from runtime import Engine
ids, ref = np.load("cache/trace.npz")["ids"].tolist(), np.load("cache/exact_logits.npy"); e = Engine("models/i4cw"); av = lambda: int(next(l for l in open("/proc/meminfo") if "MemAvailable" in l).split()[1]) / 1048576
e.forward(ids[:1]); e.reset(); L, ts = [], []; c = lambda: sum(resource.getrusage(resource.RUSAGE_SELF)[:2]); c0, w0 = c(), time.time()
for t in ids: a = time.perf_counter(); L.append(e.forward([t]).copy()); ts.append(time.perf_counter() - a)
w, cpu = time.time() - w0, c() - c0; ls = lambda x: x - np.logaddexp.reduce(x.astype(np.float64)); q, p = [ls(x) for x in L], [ls(x) for x in ref]; n = len(ids) - 1
print(f"decode median {1/np.median(ts):.2f} tok/s ({np.median(ts)*1e3:.0f} ms/token), CPU {cpu/w:.2f} cores of 22 threads, {av():.1f} GiB RAM still available")
print(f"{len(ids)} tokens vs original weights: top1 agree {np.mean([a.argmax()==b.argmax() for a,b in zip(q,p)]):.3f}, KL mean {np.mean([(np.exp(b)*(b-a)).sum() for a,b in zip(q,p)]):.4f}, NLL {np.mean([-q[i][ids[i+1]] for i in range(n)]):.3f} vs {np.mean([-p[i][ids[i+1]] for i in range(n)]):.3f}")
