"""a session file deleted by hand while the model is loaded: what do later saves do?  REV=folder .venv/bin/python exp/pmu/r_14_files.py"""
import os; exec(open(os.path.dirname(os.path.abspath(__file__)) + "/r_srv.py").read())
app, port = server(); disk = lambda: sorted((os.path.getsize(f"{app.model.dir}/{f}"), f[:14]) for f in os.listdir(app.model.dir)); listed = lambda: sorted(len(t) for t in app.model.files.values()); one = lambda k: [sy(words(2500, 77)), us(words(9000, k))]
def turn(what, ms): a, p, c, w = ask(port, ms); print(f"{what}: {p} tokens, {c} known; the list has {listed()}, the disk {len(os.listdir(app.model.dir))} file(s)", flush=True)
turn("A", one(100)); turn("a title (A is saved now)", [us("a title")]); turn("A again", one(100)); print("\nthe folder is emptied by hand"); [os.remove(f"{app.model.dir}/{f}") for f in os.listdir(app.model.dir)]
for k in (300, 500, 700): turn(f"new conversation {k}", one(k)); turn("  a title", [us("a title")])
turn("conversation 700 again", one(700)); turn("  a title", [us("a title")]); turn("A again", one(100)); os._exit(0)
