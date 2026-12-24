"""With temperature: whole steps (draft, repeated text, stopping rule, judging) must follow the main model's distribution exactly. A small made-up model and clock instead of the engine."""
import os, sys, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import chat
V, r = 6, np.random.default_rng(3); A = r.normal(0, 1.5, (V, V, V)); D = A + r.normal(0, 1.2, (V, V, V))      # next-token scores given the last two tokens: main model, and a draft that is often wrong
P = lambda M, a, b: np.exp(M[a, b] - M[a, b].max()) / np.exp(M[a, b] - M[a, b].max()).sum()
class Clock:
    now = 0.
    def perf_counter(s): return s.now
chat.time = clock = Clock()
class Draft:
    def guess(d, last, pick, stop):
        a, out, conf = d.e.h[-1], [], []; b = last; clock.now += .05
        for _ in range(7):
            p = P(D, a, b); o = np.argsort(-p); got = pick(o.copy(), np.log(p[o]))
            if got is None: break
            conf.append(p.max()); out.append(got); a, b = b, got[0]
            if stop(conf): break
        return out, conf
class Engine:
    T1, COST, DRAFT, WIDE, PF = 1., (1, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35), .05, {12: 1.5, 32: 2.}, 1 << 30
    def __init__(e): e.draft = Draft(); e.draft.e = e; e.h = [0]; e.n = 1
    def forward(e, t, raw=True): y = P(A, e.h[-1], t[0]); e.h.append(t[0]); e.n += 1; clock.now += 1; return y
    def check(e, t): e.t = list(t); clock.now += 1 + .03 * len(t); h = e.h[-1:] + e.t; return [P(A, h[i], h[i + 1]) for i in range(len(t))]
    def commit(e, k): e.h += e.t[:k]; e.n += k
c = chat.Chat.__new__(chat.Chat); c.e = Engine(); c.temp, c.top_p, c.rng, c.guess, c.t1, c.cs, c.td, c.count, c.tries, c.left, c.t = 1., 1., np.random.default_rng(5), True, 1., 1., .05, {}, 0, 1 << 30, {"content_model_end_sampling": -1}
c.dist = lambda y: (np.arange(V), y); N = int(sys.argv[1]) if len(sys.argv) > 1 else 300000; out = [1]; c.seen = chat.Repeats(); g = c.steps(1)
while len(out) < N:
    out += next(g)
    if len(c.seen.h) > 4000: c.seen.h[:] = c.seen.h[-100:]; c.seen.at.clear()           # keep it quick
x = np.array(out); C = np.zeros((V, V, V)); np.add.at(C, (x[:-2], x[1:-1], x[2:]), 1); E = C.sum(2, keepdims=True) * np.array([[P(A, a, b) for b in range(V)] for a in range(V)]); chi = ((C - E) ** 2 / np.maximum(E, 1e-9)).sum(); k = V * V * (V - 1); z = (chi - k) / (2 * k) ** .5
print(f"{len(x)} tokens in {sum(c.count.values())} steps: chi-square {chi:.0f} for {k} degrees of freedom ({z:+.1f} sigma)"); sys.exit(int(abs(z) > 4))
