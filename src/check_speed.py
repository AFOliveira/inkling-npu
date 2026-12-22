"""Real answers with and without guessing, same prompts, greedy: identical text? how fast? argv: tokens per answer, then prompt names"""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import chat; from gpu import open_engine
P = {"pt": "Explica em português de Portugal o que é uma NPU e para que serve num portátil.", "code": "Write a Python function that parses a CSV line with quoted fields, without using the csv module. Add a short docstring.", "chat": "I have eggs, rice, spinach and soy sauce. Suggest a quick dinner and tell me how to make it.", "math": "A train leaves at 14:20 and arrives at 17:05 after a 25 minute stop. How long was it moving? Show the steps."}
N = int(sys.argv[1]); c = chat.Chat(open_engine("models/i4cw", gpu="NPU_ONLY" not in os.environ), temp=0); power = open("/sys/class/power_supply/ADP1/online").read().strip() if os.path.exists("/sys/class/power_supply/ADP1/online") else "?"
e = c.e; ids = c.T.encode("The quick brown fox jumps over the lazy dog again and again today", add_special_tokens=False).ids; e.forward(ids[:1]); e.forward(ids[1:]); [e.check(ids[:n]) for n in (4, 8, 8)]; e.draft.guess(ids[0], c.pick, lambda c: False)      # first use of a request is slow
print("plugged in" if power == "1" else f"on battery (AC {power})")
for k in sys.argv[2:] or P:
    r = {}
    for g in (False, True): c.guess = g; c.reset(); c.e.time = {x: 0 for x in c.e.time}; txt = "".join(x for _, x in c.reply(P[k], N)); r[g] = (txt, c.stats, dict(sorted(c.count.items())), dict(c.e.time))
    a, b = r[False], r[True]; same = next((i for i, (x, y) in enumerate(zip(a[0], b[0])) if x != y), min(len(a[0]), len(b[0]))); print(f"{k:5} one by one {a[1]['tok_s']:.2f} tok/s, guessing {b[1]['tok_s']:.2f} tok/s = {b[1]['tok_s']/a[1]['tok_s']:.2f}x  batches {b[2]}, {c.tries} drafts  text {'identical' if a[0] == b[0] else f'same for {same} of {len(a[0])} characters'}", {x: round(v / b[1]['new'] * 1e3) for x, v in b[3].items() if x not in ('steps', 'calls', 'chain')}, "ms/token", flush=True)
