import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys; sys.path.insert(0, "src"); import chat; from gpu import open_engine
c = chat.Chat(open_engine("models/i4cw", 4096, verbose=False), temp=0); ids = c.text(open("cache/long.txt").read()); fact = "The key to the boathouse is under the blue flowerpot."
for n in map(int, sys.argv[1:]):
    for name, q in (("fact inside the document", f"Document:\n{fact}\n{c.T.decode((ids * 3)[:n])}\n\nQuestion: where is the key to the boathouse?"), ("fact before the document", f"Remember this: {fact}\n\nHere is a long document:\n{c.T.decode((ids * 3)[:n])}\n\nEnd of the document. Where did I say the key to the boathouse is?")):
        c.reset(); a = "".join(x for _, x in c.reply(q, 40)); print(f"{c.stats['prompt']:5} tokens, {name}: {a.strip()[:110]!r}", flush=True)
