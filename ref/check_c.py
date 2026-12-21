import sys, time, torch; sys.path.insert(0, "ref"); import refmodel as R
for l in (0, 21):
    for w in ("w13", "w2"):
        a, b = R.STORE.get(l, w, 5), R.STORE.get(l, w, 5, slow=True); t = time.time(); [R.STORE.get(l, w, 5) for _ in range(20)]; print(l, w, tuple(a.shape), "C==python:", torch.equal(a, b), f"{(time.time()-t)*50:.1f}ms")
db = lambda W, o: float(10 * torch.log10(W.pow(2).sum() / (W - o).pow(2).sum()))
for l in (2, 9, 21):
    U, D = R.STORE.get(l, "w13", 7), R.STORE.get(l, "w2", 7); t = time.time()
    print(l, "SQNR dB up/down", {n: (round(db(U, R.fit(U, g, qmax=q)), 1), round(db(D, R.fit(D, g, qmax=q)), 1)) for n, g, q in (("i4 CW", 0, 7), ("i4 g384", 384, 7), ("i4 g128", 128, 7), ("i4 g64", 64, 7), ("i8 CW", 0, 127))}, f"{time.time()-t:.2f}s")
