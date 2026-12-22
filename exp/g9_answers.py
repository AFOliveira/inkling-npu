"""Real answers: speed with and without guessing. argv: engine (gpu|npu), temperature, tokens, prompts"""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, resource; sys.path[:0] = ["src", "exp"]; import chat; from gpu import open_engine; from check_speed_prompts import P
c = chat.Chat(open_engine("models/i4cw", gpu=sys.argv[1] == "gpu", verbose=False), temp=float(sys.argv[2]), seed=int(os.environ.get("SEED", 1))); c.e.warm(); N = int(sys.argv[3]); cpu = lambda: sum(resource.getrusage(resource.RUSAGE_SELF)[:2])
for k in sys.argv[4:] or P:
    r = []
    for g in (False, True): c.guess = g; c.reset(); c.e.time = {x: 0 for x in c.e.time}; a, t = cpu(), time.time(); txt = "".join(x for _, x in c.reply(P[k], N)); r.append((c.stats["tok_s"], (cpu() - a) / (time.time() - t), txt, c.stats["new"]))
    same = next((i for i, (x, y) in enumerate(zip(r[0][2], r[1][2])) if x != y), len(r[0][2])); print(f"{sys.argv[1]} temp {sys.argv[2]} {k:5} one by one {r[0][0]:.1f} tok/s, guessing {r[1][0]:.1f} tok/s ({r[1][3]} tokens, {r[1][1]:.1f} CPU cores) batches {dict(sorted(c.count.items()))} {c.tries} drafts", f"same text for {same}/{len(r[0][2])}" if sys.argv[2] == "0" else "", {x: round(v / r[1][3] * 1e3, 1) for x, v in c.e.time.items() if x != "steps"}, flush=True)
