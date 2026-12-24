# args: save|compare VERSION: logits of a fixed set of batches (1, 3, 4, 6, 8, 40, 64 tokens), to check a rearrangement bit by bit; and the time per batch
e = load(args[1]); fill(e); R = {}; T = {}
for n in (1, 3, 4, 6, 8, 12, 40): e.run(ids[60:60 + n]); R[str(n)] = np.array(e.XH[:n])
for n in (1, 2, 3, 4, 5, 6, 7, 8, 64):
    t = []
    for _ in range(12 if n < 9 else 4): q = pc(); e.check(ids[60:60 + n]) if n < 9 else e.run(ids[60:60 + n]); t.append((pc() - q) * 1e3)
    T[n] = np.median(t)
R["f"] = np.array(e.forward(ids[60:124], raw=True)); f = "exp/pmu/out/ref.npz"
if args[0] == "save": np.savez(f, **R); print("saved", {k: round(v, 1) for k, v in T.items()})
else: z = np.load(f); print({k: "same" if np.array_equal(z[k], R[k]) else f"differs, max {np.abs(z[k].astype(np.float32) - R[k]).max():.4f} of {np.abs(z[k]).max():.1f}" for k in R}, {k: round(float(v), 1) for k, v in T.items()})
