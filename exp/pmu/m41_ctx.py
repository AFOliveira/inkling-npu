# time per kernel of a batch at different context lengths, real engine. args: batch, positions,..
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"; import sys, time; sys.path[:0] = ["src", "exp"]; import numpy as np; from gpu import open_engine; from tokenizers import Tokenizer
B = int(sys.argv[1]); at = list(map(int, sys.argv[2].split(","))); tk = Tokenizer.from_file("models/src/tokenizer.json"); q = tk.encode(open("/usr/lib/python3.12/argparse.py").read() + open("cache/long.txt").read() + open("/usr/lib/python3.12/tarfile.py").read()).ids; e = open_engine("models/i4cw", at[-1] + 1024, verbose=False); e.warm(); L = e.L
for p in at:
    while e.n < p: e.forward(q[e.n:min(p, e.n + 256)], False)
    e.mark(); D = {}; V = {}; W = []
    for r in range(3):
        t = time.perf_counter(); e.run(q[p:p + B]); W.append(time.perf_counter() - t); e.prof = 1; e.run(q[p:p + B]); e.prof = 0; sp = L.g_spans(); m = sp[2 * e.end - 1]
        for v, (a, b) in enumerate(e.vis):
            for c in range(a, b):
                if sp[2 * c] and m - 4e9 < sp[2 * c] < sp[2 * c + 1] <= m: n = L.g_name(c).decode(); x = (sp[2 * c + 1] - sp[2 * c]) / 3e6; D[n] = D.get(n, 0) + x; V[n, v % 6] = V.get((n, v % 6), 0) + x
    print(f"at {p}: {np.median(W)*1e3:.0f} ms for {B} tokens; " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(D.items(), key=lambda x: -x[1])[:9]), flush=True)
