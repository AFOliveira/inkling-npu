# time of checking n tokens and of a draft, relative to one token: COST, WIDE and DRAFT of the engine
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"; import sys, time; sys.path[:0] = ["src", "exp"]; import numpy as np; from gpu import open_engine
e = open_engine("models/i4cw", verbose=False); z = np.load("cache/trace.npz"); ids = z["ids"].tolist(); e.warm(); e.reset(); e.prefill(ids[:120]); T = {n: [] for n in (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32)}; pc = time.perf_counter
for r in range(12):
    for n in T:
        t = pc()
        if n == 0: e.draft.guess(ids[120], lambda i, v: (int(i[0]), None), lambda c: False)
        elif n == 1: e.forward(ids[120:121], raw=True); e.rewind(120)
        else: e.check(ids[120:120 + n])
        r > 1 and T[n].append(pc() - t)
m = {n: np.median(t) for n, t in T.items()}; print({n: round(v * 1e3, 1) for n, v in m.items()}); print({n: round(v / m[1], 2) for n, v in m.items()})
