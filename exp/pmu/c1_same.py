# is the engine deterministic? repeats the same batches through every path and compares the bits. args: version
e = load(args[0] if args else "src"); bad = 0
for T, reps in ((1, 60), (3, 30), (8, 30), (64, 6)):
    fill(e); ref = None; n = 0; worst = 0
    for i in range(reps):
        if T <= 8: a = np.array(e.check(ids[60:60 + T])); f = e.feat.copy()
        else: e.run(ids[60:60 + T]); a = np.array(e.XH[:T]); f = e.feat.copy()
        if ref is None: ref = a, f; continue
        d = not (np.array_equal(a, ref[0]) and np.array_equal(f, ref[1])); n += d; worst = max(worst, float(np.abs(a.astype(np.float32) - ref[0]).max()))
        if d and n < 4: print(f"  T={T} run {i}: rows that differ {np.flatnonzero((a != ref[0]).any(1)).tolist()}, final states equal {np.array_equal(f, ref[1])}")
    print(f"T={T}: {n} of {reps-1} repeats differ, worst {worst:.3f}"); bad += n
print("DETERMINISTIC" if not bad else "NOT DETERMINISTIC")
