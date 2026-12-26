# loads whole versions into the bench: kernels, engine, draft and chat program (gpu.cl gpu.py runtime.py chat.py libhost.so of exp/pmu/v/NAME, what is missing from src/). In scripts for q.sh run: exec(open("exp/pmu/p3_lib.py").read(), globals())
import types, ast
FILES = "gpu.cl", "gpu.py", "runtime.py", "chat.py", "libhost.so", "opts"
class Np:
    """numpy, but the draft's file is read once per bench"""
    def __getattr__(s, k): return getattr(np, k)
    def load(s, f, *a, **k):
        c = base.__dict__.setdefault("npz", {})
        if f not in c: z = np.load(f, *a, **k); c[f] = {n: z[n] for n in z.files}
        return c[f]
def module(name, path, split=False, **env):
    """split: one statement per line, so that a line tracer sees each of them"""
    src = open(path).read(); src = ast.unparse(ast.parse(src)) if split else src; m = types.ModuleType(name); m.__file__ = path; old = {k: sys.modules.get(k) for k in env}; sys.modules.update(env); p = list(sys.path)
    try: exec(compile(src, ("split:" if split else "") + path, "exec"), m.__dict__)
    finally: sys.path[:] = p; [sys.modules.pop(k, None) if v is None else sys.modules.__setitem__(k, v) for k, v in old.items()]
    m.lines = src.splitlines(); return m
def whole(name, split=False):
    d = ROOT + "/src" if name == "src" else f"{D}/v/{name}"; at = lambda f: d + "/" + f if os.path.exists(d + "/" + f) else ROOT + "/src/" + f; sha = lambda *b: hashlib.sha1(b"".join(b)).hexdigest(); raw = lambda f: open(at(f), "rb").read() if os.path.exists(at(f)) else b""
    if not os.path.isdir(d): raise SystemError(f"no folder {d}")
    key = "w" + str(int(split)) + sha(*map(raw, FILES))[:10]
    if key in made: made[key] = made.pop(key); return made[key]
    while len(made) >= 3: old = made.pop(next(iter(made))); base.L.g_drop(*old.cmds); [base.L.g_free(p) for p in old.mine]
    rt = module("runtime", at("runtime.py"), split); rt.np = Np(); g = module("gpu", at("gpu.py"), split, runtime=rt); ch = module("chat", at("chat.py"), split, runtime=rt, gpu=g)
    if not hasattr(base, "tok"): base.tok = ch.Tokenizer.from_file(ROOT + "/models/src/tokenizer.json")
    ch.Tokenizer = types.SimpleNamespace(from_file=lambda f: base.tok); e = copy.copy(base); e.__class__ = g.GpuEngine; e.mine = []; e.time = dict(gpu=0., host=0., head=0., steps=0); src = open(at("gpu.cl")).read(); op = rd(d + "/opts")
    o = f"-cl-std=CL3.0 -cl-mad-enable -cl-no-signed-zeros -DMT={g.MT} -DRR={g.RR} -DFLOOR=8192 -DNVR=200060 {op}"; blobs = [f"{D}/out/k_{x}" for x in (sha((src + open(at('gpu.py')).read() + op).encode())[:12], "p" + sha((o + src).encode())[:11])]; e.src, e.o, e.blob = src, o, next((b for b in blobs if os.path.exists(b + ".bin")), blobs[1])
    e.main = e.ok(e.L.g_program(src.encode(), o.encode(), (e.blob + ".bin").encode())); buf = g.GpuEngine.buf
    def track(shape, t=np.float32, host=True): r = buf(e, shape, t, host); e.mine.append(r.ctypes.data if host else r); return r
    def free(p): e.mine.remove(p); base.L.g_free(p)
    def fill(jobs):
        for f, o_, n, to in jobs: b = np.ascontiguousarray(f).reshape(-1).view(np.uint8)[o_:o_ + n]; e.ok(base.L.g_copy(to, b.ctypes.data, n))
    e.buf, e.free, e.fill = track, free, fill; n0 = e.L.g_count(); e.draft = None; e.build(); e.reset(); e.draft = g.GpuDraft(e, "models/i4cw/draft.npz"); e.finals(); e.reset(); e.key, e.cmds, e.chat, e.rt, e.g = key, (n0, e.L.g_count()), ch, rt, g; made[key] = e; return e
class Watch:
    """the library with a stopwatch around submitting and waiting"""
    def __init__(s, L, e): s.__dict__.update(L=L, e=e, rec=[], what={})
    def __getattr__(s, k): return getattr(s.L, k)
    def g_submit(s, a, b, n, prof):
        t = pc(); h = s.L.g_submit(a, b, n, prof); e = s.e; s.what[h] = ("draft" if a == e.draft.first else "head" if a == e.out else "main", n, t); s.rec.append(("submit", t, pc(), n)); return h
    def g_wait(s, h): t = pc(); r = s.L.g_wait(h); w = s.what.get(h, ("?", 0, t)); s.rec.append((w[0], w[2], pc(), w[1], t)); return r
PROMPTS = {"chat": "I have eggs, rice, spinach and half an onion. What can I cook in 20 minutes? Give me one recipe with steps.", "pt": "Explica em português de Portugal o que é uma NPU e para que serve num portátil.",
  "code": "Write a Python function that parses a CSV line with quoted fields, without using the csv module. Add a short docstring.", "review": "Review this code and list the bugs:\n\n" + open("exp/g14_frames.c").read()[:3000]}
def ask(e, prompt, n, temp=0, seed=0, **k):
    """one answer of up to n tokens: (tokens, seconds, the chat)"""
    e.reset(); c = e.chat.Chat(e, temp=temp, seed=seed, **k); q = c.prompt(prompt); y = c.draw(c.dist(e.prefill(q, raw=True))); c.seen = e.chat.Repeats(); c.seen.add(q); c.count, c.tries, c.left = {}, 0, n; out = [y]; it = c.steps(y); t = pc()
    while len(out) <= n and out[-1] != c.t["content_model_end_sampling"]: c.left = n + 1 - len(out); out += next(it)
    return out, pc() - t, c
