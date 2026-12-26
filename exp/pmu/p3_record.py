# records what the output layers see in real greedy answers, for tests without the GPU: at every position the main model's final state and its 1,024 best logits, the draft's 8 states, its context vector, guesses and confidences. args: file tokens names,..
exec(open("exp/pmu/p3_lib.py").read(), globals()); sys.path.insert(0, "exp"); sys.path.insert(0, "exp/pmu"); from check_speed_prompts import P as P0; from copyset import C as C0
Q = {**C0, **P0, **PROMPTS, "pt2": "Escreve um email curto a um fornecedor a pedir o envio urgente de duas encomendas de vestidos que estão atrasadas.", "pt3": "Quais são as diferenças entre IRS e IRC em Portugal? Responde em tópicos.", "chat2": "What should I check before buying a used car? Be brief.",
  "code2": "Write a C function that reverses a singly linked list in place, with a small test in main.", "json": "Return only JSON: a list of five European capitals with fields city, country, population_millions, river.", "text": "Summarise in four sentences how a heat pump works and when it is a poor choice.",
  "bash": "Give me a bash one-liner that finds the ten largest files under the current directory, and explain each part.", "story": "Write the opening of a short story about a lighthouse keeper who finds a letter. About 150 words.", "pt4": "Conta-me uma pequena história sobre um pescador da Nazaré, com cerca de 150 palavras."}
e = whole("P3_base"); d = e.draft; R = {k: [] for k in ("x", "xd", "ctx", "last", "next", "g", "cf", "ti", "tv", "name")}; t0 = pc(); K = 1024; N = int(args[1])
for name in args[2].split(","):
    e.reset(); c = e.chat.Chat(e, temp=0); y = e.prefill(c.prompt(Q[name]), raw=True); tok = int(np.argmax(y)); END = c.t["content_model_end_sampling"]; n = 0; ok = []
    while n < N and tok != END:
        g, cf = d.guess(tok, lambda a, v: (int(a[0]), None), lambda c: False); R["xd"].append(e.XH[:8].copy()); R["ctx"].append(np.asarray(d.ctx, np.float32).copy()); R["last"].append(tok); R["g"].append([t for t, _ in g]); R["cf"].append(cf); R["name"].append(name)
        y = e.forward([tok], raw=True); R["x"].append(e.XH[0].copy()); ti, tv = np.zeros(K, np.int32), np.zeros(K, np.float32); e.rt.LIB.top16(y.ctypes.data, len(y), K, ti.ctypes.data, tv.ctypes.data); tok = int(ti[0]); R["ti"].append(ti); R["tv"].append(tv.astype(np.float16)); R["next"].append(tok); n += 1
    print(f"{name}: {n} tokens, {pc() - t0:.0f} s", flush=True)
    if pc() - t0 > 135: break
np.savez(args[0], **{k: np.array(v) for k, v in R.items()}); print("saved", len(R["x"]))
