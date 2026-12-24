# at every position of greedy answers: the draft's 7 confidences and how many of its guesses are right. For tuning the guessing policy offline (m25)
import os, sys, time, json; os.environ["OPENBLAS_NUM_THREADS"] = "1"; sys.path[:0] = ["src", "exp"]; import numpy as np, chat; from gpu import open_engine; from check_speed_prompts import P
Q = dict(P); Q.update(pt2="Escreve um email curto a um fornecedor a pedir o envio urgente de duas encomendas de vestidos que estão atrasadas.", pt3="Quais são as diferenças entre IRS e IRC em Portugal? Responde em tópicos.",
  code2="Write a C function that reverses a singly linked list in place, with a small test in main.", code3="Fix this Python function and explain the bug:\ndef mean(xs):\n    s = 0\n    for x in xs:\n        s = x\n    return s / len(xs)", chat2="What should I check before buying a used car? Be brief.",
  json="Return only JSON: a list of five European capitals with fields city, country, population_millions, river.", text="Summarise in four sentences how a heat pump works and when it is a poor choice.", bash="Give me a bash one-liner that finds the ten largest files under the current directory, and explain each part.")
c = chat.Chat(open_engine("models/i4cw", verbose=False), temp=0); e = c.e; d = e.draft; e.warm(); out = {}; t0 = time.time(); keys = sys.argv[2:] or list(Q); END = c.t["content_model_end_sampling"]
for k in keys:
    c.reset(); ids = c.prompt(Q[k]); y = e.prefill(ids, raw=True); seq = [int(np.argmax(y))]; rec = []
    while len(seq) < int(sys.argv[1]) and seq[-1] != END: g, cf = d.guess(seq[-1], lambda a, v: (int(a[0]), None), lambda c: False); rec.append(([t for t, _ in g], [round(x, 4) for x in cf])); seq.append(int(np.argmax(e.forward([seq[-1]], raw=True))))
    out[k] = [(cf, next((j for j in range(7) if i + 1 + j >= len(seq) or g[j] != seq[i + 1 + j]), 7)) for i, (g, cf) in enumerate(rec)]; print(k, len(seq), f"right in a row {np.mean([r for _, r in out[k]]):.2f}", f"{time.time()-t0:.0f}s", flush=True)
    json.dump(out, open("exp/pmu/out/guesses.json", "w"))
os._exit(0)
