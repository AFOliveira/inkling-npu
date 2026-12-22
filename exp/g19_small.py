import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys; sys.path.insert(0, "src"); import chat; from gpu import open_engine
c = chat.Chat(open_engine("models/i4cw", 4096, verbose=False), temp=0); txt = open("cache/long.txt").read(); ids = c.text(txt); fact = "The key to the boathouse is under the blue flowerpot."; doc = c.T.decode(ids[:100]); print("document starts:", repr(doc[:160])); fil = "The weather in the valley was mild that year, and the farmers brought in the harvest early. Many of them repaired their barns before the first frost came. "
def ask(name, q, eff=None):
    c.reset(); old = c.effort; c.effort = c.effort if eff is None else chat.EFFORT[eff]; a = "".join(x for k, x in c.reply(q, 40 if eff is None else 160) if k == "text"); c.effort = old; print(f"{c.stats['prompt']:4} {name:44} {a.strip()[:120]!r}", flush=True)
Q = "\n\nQuestion: where is the key to the boathouse?"
ask("fact only", fact + Q); ask("fact, then ordinary prose", fact + " " + fil * 3 + Q); ask("ordinary prose, fact in the middle", fil * 2 + fact + " " + fil * 2 + Q); ask("fact, then the technical text", fact + "\n" + doc + Q); ask("technical text, then the fact", doc + "\n" + fact + Q)
ask("same as 146-token case", f"Document:\n{fact}\n{doc}{Q}"); ask("the same with low effort", f"Document:\n{fact}\n{doc}{Q}", "low"); ask("other fact", f"Document:\nMaria was born in Porto in 1984.\n{doc}\n\nQuestion: where was Maria born?"); ask("prose x20, fact first", fact + " " + fil * 20 + Q)
