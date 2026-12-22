import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, numpy as np; sys.path.insert(0, "src"); import chat; from check_speed_prompts import P
from runtime import Engine
c = chat.Chat(Engine("models/i4cw"), temp=0); r = []
for g in (False, True): c.guess = g; c.reset(); c.e.reset(); toks = []; ids = c.prompt(P["chat"]); first = c.draw(c.dist(c.e.prefill(ids, raw=True))); toks = [first]; c.count, c.tries = {}, 0; m = c.steps(first); [toks.extend(next(m)) for _ in range(40) if len(toks) < 40]; r.append(toks); c.fresh = True
a, b = r; i = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y); c.e.reset(); lg = c.e.prefill(ids + a[:i], raw=True).astype(np.float32); o = np.argsort(-lg)[:3]; print("first different token:", i, repr(c.T.decode([a[i]])), "vs", repr(c.T.decode([b[i]])), "| best three:", [(c.T.decode([int(k)]), round(float(lg[k]), 3)) for k in o])
