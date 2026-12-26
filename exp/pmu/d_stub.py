"""server and chat of version D_grow without weights: a stub engine with the real growing logic (fit, move, most, mark, save ... from gpu.py) on ordinary memory. No GPU. python exp/pmu/d_stub.py"""
import os, sys, tempfile, shutil, threading, types, json, time, http.client, ctypes; os.environ["OPENBLAS_NUM_THREADS"] = "1"; ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); D = ROOT + "/exp/pmu/v/D_grow"; T = tempfile.mkdtemp(dir=ROOT + "/cache"); os.makedirs(T + "/src")
for f in ("gpu.py", "serve.py", "chat.py", "runtime.py"): shutil.copy(f"{D}/{f}", T + "/src")
for f in ("graphs.py", "libhost.so"): os.symlink(f"{ROOT}/src/{f}", f"{T}/src/{f}")
os.symlink(ROOT + "/models", T + "/models"); sys.path.insert(0, T + "/src"); import numpy as np, gpu, runtime, chat, serve
NV = runtime.NV; free = [20 << 30]; gpu.available = lambda: free[0] - Stub.used; bad = 0; WIN = 4096
class Lib:
    def g_copy(s, to, a, n): ctypes.memmove(to, a, n); return 0
    def g_setarg(s, c, j, kind, v): Stub.args[c, j] = int(v); return 0
class Stub(gpu.GpuEngine):
    """the next token depends on all tokens before it, which are read back from the caches: a cache moved wrongly gives another answer. Every layer visit keeps the token in all 8 heads"""
    used = 0; args = {}; slow = 0; script = None
    def __init__(s, path, ctx_len=4096, gpu=True, win=WIN, **k):
        s.L, s.PF, s.win, s.n, s.hi, s.base, s.marks, s.draft, s.tag, s.mem = Lib(), (ctx_len + 15 & ~15) - 1, win, 0, 0, 0, {}, None, "stub", {}; s.cap = min(gpu_START(), s.PF + 1); s.kv, s.uses, s.past = [], {}, [(s.buf((512, 64), np.uint8).ctypes.data, 64)]
        for v in range(3): full = v < 2; c = s.cap if full else win; s.kv.append((s.cache(c), s.cache(c), c, full)); s.uses.update({(v, k): [(v, j)] for j, k in enumerate(("K", "V", "cap"))}); Stub.args.update({(v, j): s.kv[v][j] for j in range(3)})
    def buf(s, shape, t=np.float32, host=True): n = int(np.prod(shape)) * np.dtype(t).itemsize; a = np.full(n, 0xAB, np.uint8); s.mem[a.ctypes.data] = a; Stub.used += n; return a.view(t).reshape(shape)
    def free(s, p): a = s.mem.pop(p); Stub.used -= a.nbytes
    def warm(s): pass
    def slot(s, v, p): cap = Stub.args[v, 2]; return Stub.args[v, 0] + (p % cap) // 16 * gpu.KVB + p % 16 * 4
    def start(s, toks):
        assert s.n + len(toks) <= s.PF + 1, "context full"; s.n + len(toks) <= s.cap or s.fit(s.n + len(toks)); s.hi = max(s.hi, s.n + len(toks)); time.sleep(Stub.slow)
        for i, t in enumerate(toks):
            for v in range(3): ctypes.c_int32.from_address(s.slot(v, s.n + i)).value = t
    def logits(s, p):
        y = np.zeros(NV, np.float16); a = np.array([ctypes.c_int32.from_address(s.slot(v, q)).value for v, q in [(0, 0), (1, p // 2), (0, p), (2, p), (2, max(0, p - 900)), (1, max(0, p - 5000))]], np.int64); h = int((a * [3, 5, 7, 11, 13, 17]).sum() + p * 31); y[1000 + h % 5000] = 20; return y
    def forward(s, toks, want_logits=True, raw=False): s.start(toks); s.n += len(toks); return s.logits(s.n - 1) if want_logits else None
    def check(s, toks): s.start(toks); return np.stack([s.logits(s.n + i) for i in range(len(toks))])
    def commit(s, k): s.n += k
gpu_START = lambda: gpu.START
gpu.open_engine = chat.open_engine = lambda path, ctx, g=True, **k: Stub(path, ctx, **k)
def say(name, ok, more=""): global bad; bad += not ok; print(f"{name:92} {'ok' if ok else 'WRONG'}  {more}", flush=True)
def server(**k):
    a = types.SimpleNamespace(**{**dict(ctx=131072, npu_only=False, seed=0, effort=None, temp=0., top_p=1., idle=0), **k}); app = serve.Handler.app = serve.App(a); s = serve.Server(("127.0.0.1", 0), serve.Handler); threading.Thread(target=s.serve_forever, daemon=True).start(); return app, s.server_port
def post(port, ms, stream=True, give_up=None, **k):
    """(status, text, error, number of empty chunks)"""
    c = http.client.HTTPConnection("127.0.0.1", port); c.request("POST", "/v1/chat/completions", json.dumps(dict(messages=ms, stream=stream, max_tokens=12, **k)), {"Host": "127.0.0.1"}); r = c.getresponse()
    if not stream: x = json.loads(r.read()); return r.status, x.get("choices", [{}])[0].get("message", {}).get("content"), x.get("error"), 0
    if r.status != 200: return r.status, None, json.loads(r.read())["error"], 0
    text, err, empty, t = "", None, 0, time.time()
    while True:
        l = r.readline()
        if not l or b"[DONE]" in l: return r.status, text, err, empty
        if give_up and time.time() - t > give_up: c.sock and c.sock.close(); r.close(); return 0, text, None, empty
        if l.startswith(b"data: "): x = json.loads(l[6:]); err = x.get("error") or err; d = (x.get("choices") or [{}])[0].get("delta", {}); text += d.get("content") or ""; empty += d.get("content") == ""
serve.ROOT, keep = T, serve.ROOT; os.makedirs(T + "/cache/sessions"); words = lambda n, k=0: " ".join(f"w{(i * 7 + k) % 9973}" for i in range(n)); user = lambda x: [dict(role="user", content=x)]
app, port = server(); A = user(words(8000)); st, x, err, _ = post(port, A); M = app.model; n = M.e.n; say(f"{n} tokens: the caches grew from {gpu.START}", st == 200 and M.e.cap > n > 20000 and not err, f"room for {M.e.cap}, {Stub.used/1e9:.2f} GB")
Stub.fixed = None; caps = M.e.cap; M.e.reset(); M.toks = M.toks[:0]; M.turn = 0; gpu.START, s0 = 131072, gpu.START; F = Stub("", 131072); gpu.START = s0; E, M.e, M.c.e = M.e, F, F; files, M.files = M.files, {}; args_, Stub.args = Stub.args, {(v, j): F.kv[v][j] for v in range(3) for j in range(3)}; _, y, _, _ = post(port, A); say("same answer as with a cache of fixed size", x == y != "", repr(x[:40])); M.e = M.c.e = E; Stub.args = args_; M.toks = M.toks[:0]; M.turn = 0; M.files = files
# another conversation in between, then the first one from disk
post(port, A); post(port, user("hello")); z = post(port, A + [dict(role="assistant", content=x), *user("go on")]); say("another conversation in between: state saved and loaded", z[0] == 200 and len(M.files) >= 1, f"{[os.path.basename(f) for f in M.files]}")
# memory runs short
free[0] = Stub.used + gpu.RESERVE + (100 << 20); r1 = post(port, user(words(40000))); r2 = post(port, user(words(40000)), stream=False); say("prompt too long for the memory there is: error 400 in the words agents know", r1[0] == r2[0] == 400 and "maximum context length is" in r1[2]["message"] and r1[2]["code"] == "context_length_exceeded", r1[2]["message"])
z2 = post(port, A + [dict(role="assistant", content=x), *user("go on")]); say("the conversation before is still usable", z2[:2] == z[:2])
B = user(words(500, 3)); post(port, B); e = M.e; [e.move(v, e.n + 8 + 15 & ~15) for v in (0, 1)]; e.cap = e.kv[0][2]; free[0] = Stub.used + gpu.RESERVE - 1; most = e.most; e.most = lambda: 131072; r = post(port, B + [dict(role="assistant", content="k"), *user(words(300, 9))]); say("memory runs out before reading (the estimate was wrong)", bool(r[2]) and "maximum context length" in r[2]["message"], str(r[2]))
fit = type(e).fit; e.reset(); M.toks = M.toks[:0]; lim = [0]
def fit_(n):
    if n > lim[0]: raise runtime.NoRoom("test: no memory")
e.fit = fit_; lim[0] = 1 << 30; e.cap = 0; post(port, B); lim[0] = e.n + 6; full_ = B + user("c"); e.fit = lambda n: None if n <= lim[0] else fit_(n); e.reset(); M.toks = M.toks[:0]; lim[0] = len(M.toks) + 1 << 30
ids = app.R(full_, [], 0.)[0]; lim[0] = len(ids) + 2 + 5; r = post(port, full_); say("memory runs out in the middle of an answer: the answer ends there", r[0] == 200 and not r[2] and r[1] != "", repr(r[1])); del e.fit, e.most; e.cap = e.kv[0][2]; free[0] = 20 << 30; r = post(port, B); say("afterwards everything works again", r[0] == 200 and not r[2] and r[1] != "")
# clients that give up while a long text is read
C = user(words(9000, 5)); Stub.slow = .06; t = time.time(); post(port, C, give_up=.01) if False else None; c = http.client.HTTPConnection("127.0.0.1", port); c.request("POST", "/v1/chat/completions", json.dumps(dict(messages=C, stream=True, max_tokens=12)), {"Host": "127.0.0.1"}); r = c.getresponse(); time.sleep(3); r.close(); c.close(); time.sleep(1); got = M.e.n; say("client gives up while reading: what was read stays", 1000 < got < 25000 and len(M.toks) == got, f"{got} tokens"); Stub.slow = 0
post(port, user("a title please")); say("and another request in between does not lose it", any(len(t) == got - got % 256 for t in M.files.values()), f"{[os.path.basename(f) for f in M.files]}"); r = post(port, C); say("the second try goes on from there", r[0] == 200 and not r[2])
serve.time.time, tt = (lambda t0=time.time, a=time.time(): a + (t0() - a) * 40), serve.time.time; Stub.slow = .03; r = post(port, user(words(9000, 11))); serve.time.time = tt; Stub.slow = 0; say("while reading, an empty piece of text goes out every 5 s", r[3] >= 5 and r[1] != "", f"{r[3]} in {36 * 0.03 * 40:.0f} s of test time")
# what stays on disk
size = os.path.getsize; tot = lambda: sum(map(size, M.files)); serve.KEEP_BYTES = tot() + 1000 if tot() else 1; S = [dict(role="system", content=words(2500, 77))]; post(port, S + user("one")); st_ = [f for f in M.files if f.endswith("-start")]; say("instructions are marked", len(st_) == 1); serve.KEEP_BYTES = 6 << 30; post(port, S + user("one") + [dict(role="assistant", content="x"), *user(words(3000, 5))]); post(port, user("z")); post(port, S + user("one") + [dict(role="assistant", content="x"), *user(words(3000, 5)), dict(role="assistant", content="y"), *user(words(3000, 6))]); L0 = {f: len(t) for f, t in M.files.items()}; serve.KEEP = len(L0); post(port, user("zz")); gone = [L0[f] for f in L0 if f not in M.files]; say("room is made by the state that a longer one of the same conversation replaces, not by the instructions", st_[0] in M.files and len(gone) == 1, f"gone: {gone}, there: {sorted(len(t) for t in M.files.values())}")
serve.KEEP_BYTES = 1 << 20; k = len(M.files); post(port, user(words(4000, 21))); post(port, user("z")); say("too large for the disk: not saved, nothing thrown out", len(M.files) == k)
# chat
free[0] = 20 << 30; E = Stub("", 131072); C = chat.Chat(E, temp=0); say_ = lambda q, m=12: "".join(x for _, x in C.reply(q, m)); a1 = say_(words(3000, 1)); n1 = E.n; free[0] = Stub.used + gpu.RESERVE - (1 << 20); err = ""; E.cap = E.kv[0][2]
try: say_(words(20000, 2))
except RuntimeError as x: err = str(x)
say("chat: a message too long for the memory is refused with the reason", "not enough memory" in err and E.n == n1, err); free[0] = 20 << 30; a2 = say_("and then"); G = Stub("", 131072); C2 = chat.Chat(G, temp=0); b1 = "".join(x for _, x in C2.reply(words(3000, 1), 12)); b2 = "".join(x for _, x in C2.reply("and then", 12)); say("and the next message is answered as if nothing had happened", (a1, a2) == (b1, b2))
lim[0] = E.n + 20; E.fit = fit_; E.cap = 0; out = say_("x", 50); say("chat: memory runs out in the middle of an answer", C.short is not None and out != "" and not C.stats["done"], str(C.short)); del E.fit; E.cap = E.kv[0][2]; say("and the conversation goes on", say_("more") != "")
E.PF = E.n + 10; err = ""
try: say_(words(50))
except RuntimeError as x: err = str(x)
say("chat: context full", "context full" in err, err); shutil.rmtree(T); print("everything as expected" if not bad else f"{bad} WRONG"); os._exit(bad > 0)
