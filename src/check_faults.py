"""inkling serve and the chat when things go wrong, on an engine without weights: the real serve.py, chat.py and the cache logic of gpu.py on ordinary memory, answers from a script. No GPU, about half a minute.
Argument: a folder with another version of serve.py, chat.py, gpu.py and runtime.py. FAULTS_FROM: number of the first test"""
import os, sys, shutil, ctypes, json, time, threading, types, http.client, socket, subprocess, tempfile, random; os.environ["OPENBLAS_NUM_THREADS"] = "1"; HERE = os.path.dirname(os.path.abspath(__file__)); SERVER = os.environ.get("FAULTS_DIR")
FROM = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 and not SERVER else HERE; T = SERVER or tempfile.mkdtemp(prefix="faults_", dir=HERE + "/../cache")
if not SERVER:
    os.makedirs(T + "/src"); os.makedirs(T + "/cache/sessions"); os.makedirs(T + "/models/i4cw"); os.symlink(os.path.realpath(HERE + "/../models/src"), T + "/models/src"); open(T + "/models/i4cw/w.bin", "w").write("weights")
    for f in ("serve.py", "chat.py", "gpu.py", "runtime.py"): shutil.copy(f"{FROM}/{f}", T + "/src")
    for f in ("graphs.py", "libhost.so"): shutil.copy(f"{HERE}/{f}", T + "/src")
sys.path.insert(0, T + "/src"); import numpy as np, runtime, gpu, chat, serve; NV = runtime.NV; serve.ROOT = T; FREE = [20 << 30]; gpu.available = lambda: FREE[0]; DIR = T + "/cache/sessions"
class Lib:
    """what gpu.c does for the caches"""
    def __init__(s): s.m = {}
    def g_msg(s): return b"no memory"
    def g_alloc(s, n, host): a = np.zeros(n + 4096, np.uint8); p = a.ctypes.data + 4095 & ~4095; s.m[p] = a; return p
    def g_free(s, p): del s.m[p]
    def g_copy(s, to, a, n): ctypes.memmove(to, a, n); return 0
    def g_setarg(s, *a): return 0
    g_submit = g_wait = g_setarg
class Fake:
    """next tokens from SCRIPT(prompt), counted from the last token of the prompt"""
    def logits(s, p): y = np.zeros(NV, np.float16); k = p + 1 - s.at; y[s.script[k] if 0 <= k < len(s.script) else END] = 20; return y
    def warm(s): pass
    def begin_(s, toks): assert s.n + len(toks) <= s.PF + 1, "context full"
    def forward(s, toks, want_logits=True, raw=False): s.begin_(toks); s.n += len(toks); return s.logits(s.n - 1) if want_logits else None
    def check(s, toks): s.begin_(toks); return np.stack([s.logits(s.n + i) for i in range(len(toks))])
    def commit(s, k): s.n += k
class Draft(runtime.Draft):
    """its own save(), restore() and rewind() on caches of the real size; it never guesses"""
    def __init__(d, e): d.e, d.new, d.ctx, d.ahead, d.n, d.junk = e, [], np.ones(runtime.H, np.float32), None, 0, 0; d.kv = [tuple(types.SimpleNamespace(data=np.zeros((8, d.P, 128), np.float16), byte_size=8 * d.P * 256) for _ in "kv") for _ in range(3)]
    def reset(d): super().reset(); d.ctx = np.ones(runtime.H, np.float32)
    def guess(d, *a): return [], []
class Gpu(Fake, gpu.GpuEngine):
    def __init__(s, path, ctx_len=4096, win=4096, **k):
        s.L = Lib(); s.PF, s.win, s.n, s.hi, s.base, s.marks, s.draft, s.tag, s.at, s.script = (ctx_len + 15 & ~15) - 1, win, 0, 0, 0, {}, None, "0123456789ab", 0, []; s.cap = min(gpu.START, s.PF + 1); s.uses = {(v, k): [] for v in range(3) for k in ("K", "V", "cap")}; s.kv = []; s.keep = 0
        s.PAST = np.zeros(4096, np.uint8); s.draft = Draft(s)
        for v in range(3): c = s.cap if v < 2 else win; s.kv.append((s.cache(c), s.cache(c), c, v < 2))
    def begin_(s, toks): super().begin_(toks); n = len(toks); s.n + n <= s.cap or s.fit(s.n + n); s.hi = max(s.hi, s.n + n)
    def commit(s, k): s.n += k; s.draft.n = s.n
    def forward(s, *a, **k): y = super().forward(*a, **k); s.draft.n = s.n; return y
class Npu(Fake, runtime.Engine):
    def __init__(s, path, ctx_len=4096, **k): s.PF, s.n, s.draft, s.at, s.script = ctx_len - 1, 0, None, 0, []
    def reset(s): s.n = 0
MADE = []
def engine(path, ctx=4096, g=True, **k): MADE.append((Gpu if g else Npu)(path, ctx, **k)); return MADE[-1]
gpu.open_engine = chat.open_engine = engine; R = serve.Render(); END = R.t["content_model_end_sampling"]; read = serve.Model.read; SCRIPT = [None]
def script(s, ids, *a): s.e.at = len(ids); x = SCRIPT[0]; s.e.script = x[2:] if ids[-1] == R.t["content_text"] else x[1:] if ids[-1] == R.t["message_model"] else x; return read(s, ids, *a)
serve.Model.read = script
def text(x): return [R.t["message_model"], R.t["content_text"], *R.text(x), R.t["end_message"], END]
def call(name, **a): return [*R.call(dict(id="none", function=dict(name=name, arguments=json.dumps(a)))), END]
SCRIPT[0] = text("fine")
def server(**k): a = types.SimpleNamespace(**{**dict(ctx=65536, npu_only=False, seed=0, effort=None, temp=0., top_p=1., idle=0), **k}); app = serve.Handler.app = serve.App(a); s = serve.Server(("127.0.0.1", 0), serve.Handler); threading.Thread(target=s.serve_forever, daemon=True).start(); return app, s.server_port
def ask(port, ms, stream=True, **k):
    """text, known tokens, why it ended, error"""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=8); c.request("POST", "/v1/chat/completions", json.dumps({**dict(messages=ms, max_tokens=20000, stream=stream), **k}), {"Host": "127.0.0.1"}); r = c.getresponse(); out, use, why, err = "", None, None, None
    for x in ([json.loads(l[6:]) for l in r if l.startswith(b"data: {")] if stream and r.status == 200 else [json.loads(r.read())]):
        err = x.get("error") or err; use = x.get("usage") or use
        for h in x.get("choices") or []: out += (h.get("delta") or h.get("message") or {}).get("content") or ""; why = h.get("finish_reason") or why
    return out, use and use["prompt_tokens_details"]["cached_tokens"], why, err
words = lambda n, k: " ".join(f"{'river stone light paper garden window silver number'.split()[i * k % 8]} {i * k % 97}" for i in range(n // 3)); user, bot, sy = (lambda x, r=r: dict(role=r, content=x) for r in ("user", "assistant", "system")); TOOL = [dict(type="function", function=dict(name="bash", parameters={}))]
if SERVER:                                                                   # the server of the test of unloading: this file, started again by itself
    save = Gpu.save; Gpu.save = lambda s, f, p: (save(s, f, p), time.sleep(1.2), [][0] if os.environ["FAULTS_BAD"] == "1" else 0); sys.argv = [os.path.abspath(__file__), "--port", os.environ["FAULTS_PORT"], "--idle", "0.012"]; serve.main(); sys.exit()
bad = nr = 0
def test(name, f):
    global bad, nr; nr += 1
    if nr < int(os.environ.get("FAULTS_FROM", 1)): return
    quiet = open(T + "/log", "a"); err, sys.stderr = sys.stderr, quiet; FREE[0] = 20 << 30; SCRIPT[0] = text("fine")
    for x in os.listdir(DIR): os.remove(DIR + "/" + x)
    t = time.time()
    try: r = f()
    except Exception as x: r = f"{type(x).__name__}: {x}"
    finally: sys.stderr = err
    bad += r is not True; print(f"{name:75} {'ok' if r is True else f'FAILED {r}'}"[:300] + f"  {time.time() - t:.1f}s", flush=True)
def npu(): p = server(npu_only=True, ctx=8192)[1]; a = [ask(p, [user("hello")]), ask(p, [user("hello"), bot("fine"), user(words(600, 3))]), ask(p, [user("hello")], stream=False)]; return all(x[0] == "fine" for x in a) or a
def unload(wrong):
    """requests at random moments around the time the idle model leaves memory; saving takes 1.2 s. Every one has to be answered"""
    D = f"{T}/{wrong}"; os.makedirs(D + "/cache/sessions"); [shutil.copytree(f"{T}/{x}", f"{D}/{x}", symlinks=True) for x in ("src", "models")]; s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close()
    log = open(D + "/log", "w"); P = subprocess.Popen([sys.executable, os.path.abspath(__file__)], env={**os.environ, "FAULTS_DIR": D, "FAULTS_PORT": str(p), "FAULTS_BAD": str(wrong)}, stderr=log); rng = random.Random(1); a = []
    try:
        for _ in range(100):
            try: socket.create_connection(("127.0.0.1", p)).close(); break
            except OSError: time.sleep(.1)
        for i in range(5):
            try: a.append(ask(p, [user(words(1500, i * 2 + 3))])[0])
            except Exception as x: a.append(type(x).__name__)
            time.sleep(rng.uniform(.9, 2.6))
    finally: P.kill(); P.wait()
    n = open(D + "/log").read().count("model unloaded"); return (a == ["fine"] * 5 and n > 1) or (a, f"{n} times unloaded")
def both():
    out = {}; ts = [threading.Thread(target=lambda w=w: out.update({w: unload(w)})) for w in (0, 1)]; [t.start() for t in ts]; [t.join() for t in ts]; return out == {0: True, 1: True} or out
def spare():
    """as many saved states as are kept: loading the oldest while a new one is saved must not delete it"""
    app, p = server(); one = [user(words(1500, 3))]
    for k in range(serve.KEEP + 1): ask(p, one if not k else [user(words(1500, 2 * k + 3))]); time.sleep(.02)
    r = ask(p, one + [bot("fine"), user("and?")]); return r[1] > 1000 or r
def long():
    app, p = server(); q = [user(words(3000, 3))]; SCRIPT[0] = text(words(5000, 5)); r = ask(p, q); SCRIPT[0] = text("fine"); ask(p, [user(words(1500, 7))]); y = ask(p, q + [bot("something else"), user("and?")]); return (len(r[0]) > 9000 and y[1] > 2500) or (len(r[0]), y)
def cut(how):
    app, p = server(); SCRIPT[0] = call("bash", command="rm -rf build " + words(3000, 3))
    if how == "memory": ask(p, [user("hi")], tools=TOOL); SCRIPT[0] = call("bash", command="rm -rf build " + words(9000, 3)); fit = Gpu.fit; Gpu.fit = lambda s, n: fit(s, n) if n <= 4096 else (_ for _ in ()).throw(runtime.NoRoom("no memory"))
    try: r = ask(p, [user("clean up")], tools=TOOL, **(dict(max_tokens=100) if how == "limit" else {}))
    finally:
        if how == "memory": Gpu.fit = fit
    return (r[2] is None and r[3] is not None and (r[3]["code"] == "context_length_exceeded") == (how == "memory")) or r
def short(when):
    """a saved state that is cut short"""
    app, p = server(); q = [user(words(3000, 3))]; ask(p, q); ask(p, [user(words(1500, 7))]); f = max((DIR + "/" + x for x in os.listdir(DIR)), key=os.path.getsize); os.truncate(f, os.path.getsize(f) - (5 << 20) if when != "most" else 9000)
    if when == "at the start": app, p = server()
    a = [ask(p, q + [bot("fine"), user("and?")]) for _ in range(2)]; return all(x[0] == "fine" for x in a) or a
def deleted():
    app, p = server(); q = [user(words(3000, 9))]; ask(p, [user(words(3000, 3))]); ask(p, [user(words(1500, 7))]); [os.remove(DIR + "/" + f) for f in os.listdir(DIR)]; ask(p, q); ask(p, [user(words(1500, 13))]); y = ask(p, q + [bot("something else"), user("and?")]); return y[1] > 2500 or (y, os.listdir(DIR))
def weights():
    app, p = server(); q = [user(words(3000, 3))]; ask(p, q); ask(p, [user(words(1500, 7))]); time.sleep(.01); open(T + "/models/i4cw/w.bin", "w").write("WEIGHTS"); app, p = server(); r = ask(p, q + [bot("fine"), user("and?")]); return r[1] == 0 or r
def ctrl_c(first):
    """Ctrl-C while a long message is read; then an ordinary question"""
    e = engine("", 65536, win=gpu.WIN); c = chat.Chat(e, temp=0); e.script = text("fine")[2:]
    def say(q): e.at = e.n + len(c.pending) + len(c.prompt(q)); return "".join(x for _, x in c.reply(q)).strip()
    if not first: assert say("hello") == "fine"
    f = e.forward; runs = []
    def stop(*a, **k): runs.append(1); c.stop = len(runs) == 3; return f(*a, **k)
    e.forward = stop; e.at = 1 << 30; t = "".join(x for _, x in c.reply(words(9000, 3))); e.forward = f; n = e.n; ok = t == "" and len(runs) == 3 and not c.stats["done"]; a = say("still there?"); return (ok and a == "fine") or (t, len(runs), n, a)
def two():
    """a second engine must not start when there is no room for it, nor end up on the NPU, which takes as much"""
    old = runtime.available; runtime.available = lambda: 9 << 30
    try: runtime.claim(T + "/models/i4cw"); return "started with 9 GB free"
    except MemoryError as x: return not isinstance(x, (OSError, RuntimeError)) and "another inkling" in str(x) or str(x)
    finally: runtime.available = old
test("--npu-only: requests are answered", npu); test("requests while the idle model is unloaded, saving works or fails", both); test("the state that is about to be loaded is not deleted", spare); test("an answer of more than 3,073 tokens: its question is still saved", long)
test("memory runs out inside a tool call: an error, not half a command", lambda: cut("memory")); test("the same at the client's own limit", lambda: cut("limit")); test("saved state cut short, found at the start", lambda: short("at the start")); test("saved state cut short while running", lambda: short("later")); test("saved state of which most is missing", lambda: short("most"))
test("saved states deleted by hand: saving goes on", deleted); test("other weights: saved states are not used", weights); test("Ctrl-C while the first message is read", lambda: ctrl_c(True)); test("Ctrl-C while a later message is read", lambda: ctrl_c(False)); test("no second engine without room for it", two)
if bad: print(open(T + "/log").read()[-1500:] if "-v" in sys.argv else "", end="")
shutil.rmtree(T); print("all right" if not bad else f"{bad} FAILED"); sys.exit(bad > 0)
