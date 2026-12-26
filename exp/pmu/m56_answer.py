# where the time of real answers goes: main model, output layer, draft, its output layer, the CPU in between; and how many guesses are kept. An engine of its own (stop the bench first: exp/pmu/checks.sh). args: [tokens per answer 220] [names,..]
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"; import sys, time, collections; sys.path[:0] = ["src", "exp"]; import numpy as np, chat; from gpu import open_engine
P = {"chat": "I have eggs, rice, spinach and half an onion. What can I cook in 20 minutes? Give me one recipe with steps.", "pt": "Explica em português de Portugal o que é uma NPU e para que serve num portátil.", "code": "Write a Python function that parses a CSV line with quoted fields, without using the csv module. Add a short docstring.",
     "review": "Review this code and list the bugs:\n\n" + open("exp/g14_frames.c").read()[:3000] if os.path.exists("exp/g14_frames.c") else "Review: x = x + 1"}
N = int(sys.argv[1]) if len(sys.argv) > 1 else 220; names = sys.argv[2].split(",") if len(sys.argv) > 2 else list(P); e = open_engine("models/i4cw", 8192, verbose=False); L = e.L; pc = time.perf_counter; e.warm(); rec = []; sub, wait = L.g_submit, L.g_wait; what = {}
class Lib:                                                                   # the library with a stopwatch around the two calls that matter
    def __getattr__(s, k): return getattr(L, k)
    def g_submit(s, a, b, n, prof):
        t = pc(); h = sub(a, b, n, prof); u = pc(); what[h] = ("draft" if e.draft and a == e.draft.first else "head" if a == e.out else "main", n, t); rec.append(("submit", t, u, n)); return h
    def g_wait(s, h): t = pc(); r = wait(h); u = pc(); w = what.get(h, ("?", 0, t)); rec.append((w[0], w[2], u, w[1], t)); return r
e.L = Lib()
for name in names:
    e.reset(); c = chat.Chat(e, temp=0); ids = c.pending + c.prompt(P[name]); y = c.draw(c.dist(e.prefill(ids, raw=True))); c.left = N; c.seen = chat.Repeats(); c.seen.add(ids); c.count, c.tries = {}, 0; n = 0; rec.clear(); t0 = pc(); steps = c.steps(y)
    while n < N:
        c.left = N - n; new = next(steps); n += len(new)
        if new[-1] == c.t["content_model_end_sampling"]: break
    t1 = pc(); T = t1 - t0; busy = collections.Counter(); end = t0; cpu = collections.Counter()
    for k, a, b, m, *w in sorted((r for r in rec if r[0] != "submit"), key=lambda r: r[2]):
        busy[k] += max(0, b - max(a, end)); cpu["before " + k] += max(0, a - end); end = max(end, b)
    s = sum(c.count.values()); print(f"{name:7s} {n} tokens at {n / T:.1f} tok/s, {s} steps, {n / s:.2f} tokens per step, drafts {c.tries}; ms per token: " + ", ".join(f"{k} {v / n * 1e3:.2f}" for k, v in busy.most_common()) + "; CPU " + ", ".join(f"{k} {v / n * 1e3:.2f}" for k, v in cpu.most_common()) + f"; after the last {(t1 - end) / n * 1e3:.2f}; submitting {sum(b - a for k, a, b, *_ in rec if k == 'submit') / n * 1e3:.2f}")
    print("        batch sizes " + " ".join(f"{k}:{v}" for k, v in sorted(c.count.items())) + "; median ms " + " ".join(f"{k}{m}:{np.median(v) * 1e3:.1f}" for (k, m), v in sorted(((key, [r[2] - r[1] for r in rec if r[0] == key[0] and r[3] == key[1]]) for key in {(r[0], r[3]) for r in rec if r[0] != "submit"}))), flush=True)
