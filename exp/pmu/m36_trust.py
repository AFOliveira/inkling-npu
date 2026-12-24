# settings of the repeated-text guesses, in turns in one process. args: rounds, prompts,.. settings EDGE,LEARN or off
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"; import sys, time, numpy as np; sys.path[:0] = ["src", "exp", "exp/pmu"]; import chat; from check_speed_prompts import P; from copyset import C; from gpu import open_engine
c = chat.Chat(open_engine("models/i4cw", verbose=False), temp=0); e = c.e; e.warm(); Q = {**C, **P}; find = chat.Repeats.find; R = {}; sz = {**dict(enumerate(e.COST, 1)), **e.WIDE}; ks = sys.argv[2].split(",")
for r in range(int(sys.argv[1])):
    for v in sys.argv[3:] if r % 2 == 0 else sys.argv[:2:-1]:
        chat.Repeats.find = (lambda s, x, most: ([], np.zeros(0))) if v == "off" else find
        if v != "off": chat.Chat.EDGE, chat.Chat.LEARN, chat.Chat.HOPE = map(float, v.split(","))
        for k in ks: c.reset(); "".join(x for _, x in c.reply(Q[k], 300)); R.setdefault((v, k), []).append((c.stats["tok_s"], c.stats["new"] / (sum(np.interp(n, list(sz), list(sz.values())) * m for n, m in c.count.items()) + e.DRAFT * c.tries)))
for v in sys.argv[3:]: print(f"{v:12s}", "  ".join(f"{k} {np.mean([x[0] for x in R[v, k]]):.1f} ({np.mean([x[1] for x in R[v, k]]):.2f})" for k in ks))
