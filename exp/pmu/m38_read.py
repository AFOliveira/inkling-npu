# reading speed on real text, versions in turns, and whether the state afterwards is the same to the bit. args: tokens, versions (NAME or NAME@batch)
from tokenizers import Tokenizer; tk = Tokenizer.from_file("models/src/tokenizer.json"); N = int(args[0]); q = (tk.encode(open("/usr/lib/python3.12/argparse.py").read()[:N * 3]).ids + tk.encode(open("cache/long.txt").read()).ids)[:N + 1]; R, Y = {}, {}; import sys
for r in range(6):
    for v in args[1:][::1 if r % 2 == 0 else -1]:
        n, _, b = v.partition("@"); e = load(n); b = int(b or e.build.__globals__["MT"]); e.reset(); t = pc()
        for i in range(0, N, b): e.forward(q[i:min(N, i + b)], False)
        R.setdefault(v, []).append(N / (pc() - t)); Y[v] = e.forward(q[N:N + 1], raw=True).copy()
for v in args[1:]: print(f"{v:12s} {np.mean(R[v]):6.1f} tok/s {[round(x, 1) for x in R[v]]}  {'same bits' if np.array_equal(Y[v], Y[args[1]]) else 'DIFFERENT'}   {rd('/sys/class/drm/card1/gt_act_freq_mhz').strip()} MHz")
