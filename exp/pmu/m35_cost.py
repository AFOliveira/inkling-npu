# time of checking n tokens and of a draft, relative to one token: COST, WIDE and DRAFT of the engine. args: context length
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"; import sys, time; sys.path[:0] = ["src", "exp"]; import numpy as np; from gpu import open_engine
e = open_engine("models/i4cw", verbose=False); z = np.load("cache/trace.npz"); P = int(sys.argv[1]); from tokenizers import Tokenizer; ids = Tokenizer.from_file("models/src/tokenizer.json").encode(open("src/check_serve.py").read() + open("/usr/lib/python3.12/argparse.py").read()).ids; e.warm(); e.reset(); e.prefill(ids[:P]); T = {n: [] for n in (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32)}; pc = time.perf_counter
for r in range(12):
    for n in T:
        t = pc()
        if n == 0: e.draft.guess(ids[P], lambda i, v: (int(i[0]), None), lambda c: False)
        elif n == 1: e.forward(ids[P:P + 1], raw=True); e.rewind(P)
        else: e.check(ids[P:P + n])
        r > 1 and T[n].append(pc() - t)
m = {n: np.median(t) for n, t in T.items()}; print({n: round(v * 1e3, 1) for n, v in m.items()}); print({n: round(v / m[1], 2) for n, v in m.items()})
