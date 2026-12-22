import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, numpy as np; sys.path[:0] = ["src", "exp"]; import chat; from runtime import Engine; from check_speed_prompts import P
c = chat.Chat(Engine("models/i4cw", verbose=False), seed=int(sys.argv[1])); c.e.warm(); pr = c.pick; log = []
j = c.judge; c.judge = lambda d, t, q: (lambda r: (log.append((float(q[1][q[0] == t][0]) if q else 1., float(q[1][0]) if q else 1., r is None)), r)[1])(j(d, t, q))
for k in sys.argv[2:]:
    c.reset(); log.clear(); "".join(x for _, x in c.reply(P[k], 110)); work = sum(v * chat.COST[n - 1] for n, v in c.count.items()) + c.tries * .17; a = np.array(log); hi = a[:, 1] > .8
    print(f"{k:5} {c.stats['new']} tokens, work {work:.0f} single steps -> {c.stats['new']/work:.2f}x  ({c.stats['tok_s']:.1f} tok/s)  batches {dict(sorted(c.count.items()))}, {c.tries} drafts, guesses kept {a[:, 2].mean():.2f} of {len(a)}; when sure {a[hi, 2].mean():.2f}, unsure {a[~hi, 2].mean():.2f}", flush=True)
