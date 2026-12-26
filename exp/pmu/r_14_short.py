"""a session file that ends inside its list of tokens: is anything saved after the start?"""
import os; exec(open(os.path.dirname(os.path.abspath(__file__)) + "/r_srv.py").read())
f = T + "/cache/sessions/stub-9999-0123456789abcdef"; np.concatenate([np.array([9999, 0], np.int64).view(np.int32)[:2], np.arange(100, dtype=np.int32)]).tofile(f)
app, port = server(); r = ask(port, [us("hello")]); print("after the start: still on disk", os.path.exists(f), "- still in the list:", f in app.model.files, flush=True); ask(port, [us(words(9000, 100))]); ask(port, [us("a title")]); print("a conversation of 26,000 tokens was saved afterwards:", any(len(t) > 20000 for t in app.model.files.values()), flush=True); os._exit(0)
