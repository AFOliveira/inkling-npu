import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, resource, numpy as np; sys.path[:0] = ["src", "exp"]; import chat; from runtime import Engine; from check_speed_prompts import P
av = lambda: int(next(l for l in open("/proc/meminfo") if "MemAvailable" in l).split()[1]) / 1048576; m0 = av(); c = chat.Chat(Engine("models/i4cw", verbose=False), seed=1); c.e.warm(); print(f"RAM {m0 - av():.1f} GiB used, {av():.1f} GiB still available")
cpu = lambda: sum(resource.getrusage(resource.RUSAGE_SELF)[:2])
for k in P:
    r = []
    for g in (False, True): c.guess = g; c.reset(); a, t = cpu(), time.time(); "".join(x for _, x in c.reply(P[k], 45)); r.append((c.stats["tok_s"], (cpu() - a) / (time.time() - t)))
    print(f"temperature 0.7 {k:5} one by one {r[0][0]:.2f} tok/s ({r[0][1]:.1f} cores), guessing {r[1][0]:.2f} tok/s ({r[1][1]:.1f} cores)", flush=True)
