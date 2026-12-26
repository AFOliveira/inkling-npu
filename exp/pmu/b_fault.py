# planted faults: version args[1] leaves out work on purpose; the logits must still be those of args[0]
A, B = load(args[0]), load(args[1]); bad = 0
for e in (A, B): e.reset(); e.prefill(ids[:200])
for T in (1, 2, 3, 4, 6, 8, 1, 5):
    y = []
    for e in (A, B): t = pc(); e.run(ids[200:200 + T]); w = pc() - t; e.head(0, T); y.append((e.LG[:T].copy(), w))
    same = np.array_equal(y[0][0], y[1][0]); bad += not same; print(f"T={T}: {'identical' if same else 'DIFFERENT'}, {y[0][1]*1e3:.0f} and {y[1][1]*1e3:.0f} ms", flush=True)
