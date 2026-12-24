# records greedy answers to copyset.py: prompt and answer tokens. args: tokens per answer, off: without looking for repeated text, prompts
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"; import sys, time, numpy as np; sys.path[:0] = ["src", "exp", "exp/pmu"]; import chat; from check_speed_prompts import P; from copyset import C; from gpu import open_engine
c = chat.Chat(open_engine("models/i4cw", verbose=False), temp=0); e = c.e; e.warm(); D = {}; steps = c.steps
def rec(last):
    c.out.append(last)
    for new in steps(last): c.out += new; yield new
c.steps = rec
if 'off' in sys.argv: chat.Repeats.find = lambda s, x, most: ([], np.zeros(0))
only = [x for x in sys.argv[2:] if x != 'off']
for k, q in {**C, **{k: P[k] for k in ("code", "math", "chat", "pt")}}.items():
    if only and k not in only: continue
    c.reset(); ids = c.prompt(q); c.out = []; txt = "".join(x for _, x in c.reply(q, int(sys.argv[1]))); s = c.stats; D[k + ".p"], D[k + ".a"] = np.array(ids), np.array(c.out); print(f"{k:9s} {s['prompt']} read in {s['prefill_s']:.1f} s, {s['new']} new at {s['tok_s']:.1f} tok/s, {s['new'] / sum(c.count.values()):.2f} a step", flush=True); open(f"exp/pmu/out/copy_{k}.txt", "w").write(txt)
if not only and "off" not in sys.argv: np.savez("exp/pmu/out/copy.npz", **D)
