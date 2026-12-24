# whole answers with guessing: speed, steps by batch size, and where the time goes. args: tokens, prompts...
import os, sys, time; os.environ["OPENBLAS_NUM_THREADS"] = "1"; sys.path[:0] = ["src", "exp"]; import chat; from check_speed_prompts import P; from gpu import open_engine
c = chat.Chat(open_engine("models/i4cw", verbose=False), temp=0); e = c.e; e.warm(); tot = [0, 0.]
for k in sys.argv[2:]:
    c.reset(); e.time.update({x: 0 for x in e.time}); "".join(x for _, x in c.reply(P[k], int(sys.argv[1]))); s = c.stats; n = sum(c.count.values()); dt = s["new"] / s["tok_s"]; tot[0] += s["new"]; tot[1] += dt
    print(f"{k:5s} {s['tok_s']:5.1f} tok/s, {s['new']} tokens in {n} steps ({s['new']/n:.2f} each), drafts {c.tries}; per step: all {dt/n*1e3:.1f} ms, model {e.time['gpu']/n*1e3:.1f}, draft {e.time.get('draft',0)/max(1,c.tries)*1e3:.1f} (chain {e.time.get('chain',0)/max(1,c.tries)*1e3:.1f}); batch sizes {dict(sorted(c.count.items()))}", flush=True)
print(f"all   {tot[0]/tot[1]:.2f} tok/s")
