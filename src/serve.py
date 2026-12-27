"""inkling serve: Inkling 2 Mini behind an OpenAI-style API on this laptop only, for pi, OpenCode and the like.
The model is loaded by the first request and unloaded again when nobody has asked anything for a while."""
import argparse, glob, hashlib, json, os, select, signal, socket, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT + "/src")
NAME, KEEP, KEEP_BYTES, TAIL = "inkling-2-mini", 8, 6 << 30, 320            # saved states on disk: at most this many, this many bytes and an eighth of the free space; agents put the date and folder in the last TAIL tokens of their instructions
EFFORT = {"none": 0.0, "off": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}
FULL = "This model's maximum context length is {} tokens. However, your messages resulted in {} tokens."      # pi and OpenCode know this sentence and shorten the conversation
class Bad(Exception): pass                                                   # the request cannot be answered as asked
class Gone(Exception): pass                                                  # the client hung up
def say(*a): print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)
dumps = lambda x, **k: json.dumps(x, ensure_ascii=False, separators=(",", ":"), **k)

class Render:
    """messages -> tokens, as in the checkpoint's chat_template.jinja. What the model wrote itself is put back token for token, so that nothing has to be read twice."""
    def __init__(s):
        from tokenizers import Tokenizer
        s.T = Tokenizer.from_file(ROOT + "/models/src/tokenizer.json"); s.T.encode_special_tokens = True      # typed text is never read as control tokens
        s.t = {k: s.T.token_to_id(f"<|{k}|>") for k in ("message_system", "message_user", "message_model", "message_tool", "content_text", "content_thinking", "content_xml", "content_invoke_tool_json", "end_message", "content_model_end_sampling")}; assert None not in s.t.values(); s.seen = {}
    def text(s, x): return s.T.encode(x, add_special_tokens=False).ids
    def block(s, role, kind, x, name=""): return [s.t["message_" + role], *s.text(name), s.t["content_" + kind], *s.text(x), s.t["end_message"]]
    def remember(s, key, toks, extra=None):
        s.seen[key] = toks, extra
        while len(s.seen) > 4000: s.seen.pop(next(iter(s.seen)))
    def own(s, kind, x): return s.seen[kind, x][0] if (kind, x) in s.seen else s.block("model", kind, x)
    def call(s, c):
        f = c.get("function") or {}; name, a = f.get("name"), f.get("arguments") or "{}"; old = s.seen.get(("call", c.get("id")))
        if not isinstance(name, str): raise Bad("a tool call needs a function name")
        if old and old[1] == (name, a): return old[0]
        try: a = json.loads(a) if isinstance(a, str) else a
        except ValueError: a = {"_invalid": a}
        if not isinstance(a, dict): a = {"_invalid": a}
        return s.block("model", "invoke_tool_json", '{"name":' + dumps(name) + ',"args":{' + ",".join(dumps(k) + ":" + dumps(v) for k, v in sorted(a.items())) + "}}", name)
    def __call__(s, messages, tools, effort):
        """(tokens, where the instructions end)"""
        out, head, names = [], None, {}; level = s.block("system", "text", f"Thinking effort level: {effort or 0}")
        if tools:
            fs = [(t, t.get("function") or t) for t in tools]; out += s.block("system", "xml", dumps([dict(description=f.get("description") or "", name=f["name"], parameters=f.get("parameters") or {}, type=t.get("type") or "function") for t, f in fs], sort_keys=True), "tool_declare")
        for m in messages:
            role = {"developer": "system", "assistant": "model"}.get(m.get("role"), m.get("role")); c = m.get("content")
            if role not in ("system", "user", "model", "tool"): raise Bad(f"unknown role {role!r}")
            if head is None and role != "system": head = len(out); out += level
            parts = [c] if isinstance(c, str) else [p if isinstance(p, str) else p.get("text", "") if p.get("type", "text") in ("text", "input_text") else (_ for _ in ()).throw(Bad(f"this server only reads text, not {p.get('type')}")) for p in c or []]
            if role == "model":
                r = m.get("reasoning_content") or m.get("reasoning"); calls = m.get("tool_calls") or []
                if r: out += s.own("thinking", r)
                for p in parts:
                    if p or not (calls or r): out += s.own("text", p)
                for k in calls: names[k.get("id")] = (k.get("function") or {}).get("name", ""); out += s.call(k)
                out.append(s.t["content_model_end_sampling"])
            else:
                for p in parts or [""]: out += s.block(role, "text", p, (m.get("name") or names.get(m.get("tool_call_id"), "")) if role == "tool" else "")
        return (out + level, len(out)) if head is None else (out, head)

class Reader:
    """tokens -> ('thinking' | 'text' | 'call' | 'args', text) as the model writes them"""
    def __init__(s, R, kind, first): s.R, s.t, s.kind, s.raw, s.buf, s.shown, s.name, s.calls = R, R.t, kind, list(first), [], "", "", 0; s.full = ""; s.open = None
    def __call__(s, tok):
        t = s.t; s.raw.append(tok)
        if tok == t["message_model"]: s.raw, s.buf, s.shown, s.full, s.kind = [tok], [], "", "", "name"; return
        if tok == t["end_message"]: yield from s.close(); return
        if s.kind == "name" and tok in (t["content_text"], t["content_thinking"], t["content_invoke_tool_json"], t["content_xml"]):
            s.name = s.R.T.decode(s.buf); s.kind = {t["content_thinking"]: "thinking", t["content_invoke_tool_json"]: "tool"}.get(tok, "text"); s.buf, s.shown = [], ""; return
        s.buf.append(tok)
        if s.kind == "name": return
        s.full = s.R.T.decode(s.buf, skip_special_tokens=False)
        if s.full.endswith("\ufffd"): return
        if s.kind == "tool": yield from s.args(s.full.rstrip()[:-2]); return     # the last brace closes the envelope, not the arguments
        x, s.shown = s.full[len(s.shown):], s.full; yield s.kind, x
    def args(s, upto):
        if s.open is None:
            i = upto.find('"args":')
            if i < 0: return
            try: s.name = json.loads(upto[:i].rstrip().rstrip(",") + "}")["name"]
            except (ValueError, KeyError, TypeError): pass
            s.open = i + 7; s.id = "call_" + uuid.uuid4().hex[:16]; s.sent = ""; yield "call", (s.calls, s.id, s.name); s.calls += 1
        a = upto[s.open:]
        if len(a) > len(s.sent): x, s.sent = a[len(s.sent):], a; yield "args", x
    def close(s):
        if s.kind == "tool":
            x = s.full.rstrip(); yield from s.args(x[:-1] if x.endswith("}") else x)
            if s.open is not None: s.R.remember(("call", s.id), s.raw, (s.name, s.sent))
        elif s.kind in ("text", "thinking"): s.R.remember((s.kind, s.full), s.raw)
        s.kind, s.open, s.raw, s.buf, s.full, s.shown = None, None, [], [], "", ""

class Model:
    def __init__(s, a):
        import numpy as np; from chat import Chat; from gpu import GpuEngine, open_engine, NoRoom
        s.np, s.NoRoom = np, NoRoom; s.e = open_engine(ROOT + "/models/i4cw", a.ctx, not a.npu_only, **({} if a.npu_only else dict(win=4096))); s.c = Chat(s.e, seed=a.seed); s.e.warm(); s.toks = np.zeros(0, np.int32); s.turn = 0; s.gpu = isinstance(s.e, GpuEngine); s.dir = ROOT + "/cache/sessions"; s.files = {}
        if s.gpu:
            os.makedirs(s.dir, mode=0o700, exist_ok=True)
            w = ROOT + "/models/i4cw/"; s.key = f"{s.e.tag}-" + hashlib.sha1(repr([(f, (x := os.stat(w + f)).st_size, x.st_mtime_ns) for f in sorted(os.listdir(w)) if f.endswith((".bin", ".npz", ".json"))]).encode()).hexdigest()[:8]      # the version of the kernels and of the weights
            for f in glob.glob(s.dir + "/*"):
                try:
                    if not os.path.basename(f).startswith(s.key) or f.endswith(".part"): raise ValueError
                    with open(f, "rb") as h: n = int(np.fromfile(h, np.int64, 1)[0]); s.files[f] = np.fromfile(h, np.int32, n); assert len(s.files[f]) == n and os.path.getsize(f) == 8 + 4 * n + s.e.size(n)
                except (ValueError, IndexError, AssertionError): s.drop(f)       # another version of the kernels, or cut short
    def drop(s, f):
        s.files.pop(f, None)
        try: os.remove(f)
        except FileNotFoundError: pass
    def common(s, a, b): n = min(len(a), len(b)); d = s.np.flatnonzero(a[:n] != b[:n]); return int(d[0]) if len(d) else n
    def saved(s, ids): return max((f for f, t in s.files.items() if len(t) <= len(ids) and s.common(t, ids) == len(t)), key=lambda f: len(s.files[f]), default=None)      # longest saved start of ids
    def tidy(s, ids, more, need):
        """room on disk for `more` bytes, the state after `ids`; False if it is too large. The file `need` stays: it is about to be loaded. A state that `ids` continues goes first (not the instructions, marked -start: every conversation
        begins with them), then what has not been used for longest"""
        d = os.statvfs(s.dir); size = {f: os.path.getsize(f) for f in s.files}; most = min(KEEP_BYTES, (d.f_bavail * d.f_frsize + sum(size.values())) // 8)
        more += size.get(need, 0); keep = KEEP - (need in size)
        if more > most: return False
        old = sorted(s.files.keys() - {need}, key=lambda f: (f.endswith("-start") or len(s.files[f]) > len(ids) or s.common(s.files[f], ids) < len(s.files[f]), os.path.getmtime(f)))
        while len(old) >= keep or sum(size[f] for f in old) + more > most: s.drop(old.pop(0))
        return True
    def store(s, p, start=False, need=None):
        """keep the state after the first p tokens on disk, unless most of it is there already"""
        s.look(); ids = s.toks[:p].copy(); old = s.saved(ids)
        if not s.gpu or p < 1000 or p - (len(s.files[old]) if old else 0) < max(1000, p // 32) or p not in s.e.marks or s.e.reach(p) != p: return
        f = f"{s.dir}/{s.key}-{p}-{hashlib.sha1(ids.tobytes()).hexdigest()[:16]}" + "-start" * start; t = time.time()
        try:
            if not s.tidy(ids, 8 + 4 * p + s.e.size(p), need): return say(f"the state after {p} tokens is not saved: {s.e.size(p) / 1e9:.1f} GB is too much for this disk")
            with open(os.open(f + ".part", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as h: s.np.array([p], s.np.int64).tofile(h); ids.tofile(h); h.flush(); s.e.save(h, p)
            os.rename(f + ".part", f)
        except OSError as x: say(f"could not save the state: {x}"); os.path.exists(f + ".part") and os.remove(f + ".part"); return
        s.files[f] = ids; say(f"saved the first {p} tokens ({os.path.getsize(f) / 1e6:.0f} MB, {time.time() - t:.1f}s)")
    def look(s): s.files = {f: t for f, t in s.files.items() if os.path.exists(f)}      # someone may have deleted some
    def park(s, keep=0, need=None):
        if s.turn > keep: s.store(s.turn, need=need)
    def hold(s):
        """a long answer runs over what the sliding caches still have of its question: save that state just before"""
        if s.gpu and s.turn and s.e.hi + s.e.BATCH > s.turn + s.e.win - 1023: s.store(s.turn); s.turn = 0
    def begin(s, ids):
        """go to the longest start of ids that is in the caches or on disk"""
        s.look(); e, L = s.e, s.common(s.toks, ids[:-1]); e.fit(len(ids) + 1); live = e.reach(L); f = s.saved(ids[:-1]); s.park(live, f)
        if f and f in s.files and len(s.files[f]) > live + 100:
            try:
                with open(f, "rb") as h: h.seek(8 + 4 * len(s.files[f])); e.restore(h, len(s.files[f]), len(ids))
                os.utime(f); s.toks = s.files[f].copy(); return len(s.toks)
            except s.NoRoom: raise
            except Exception as x: say(f"could not load a saved state: {type(x).__name__} {x}"); s.drop(f); e.reset(); live = 0
        e.rewind(live); s.toks = s.toks[:e.n]; return e.n
    def read(s, ids, stops, alive):
        """run the tokens that are not in the caches yet; returns the logits after the last one"""
        e = s.e; size = e.BATCH; stops = sorted(p for p in stops if p > e.n) + [len(ids)]; y = None; told = time.time()
        while e.n < len(ids):
            s.turn = e.n if e.n in e.marks else s.turn; alive(); p = next(p for p in stops if p > e.n); n = min(size - e.n % size, p - e.n); y = e.forward(ids[e.n:e.n + n].tolist(), e.n + n == len(ids), raw=True); s.toks = ids[:e.n]
            if e.n in stops[:-1] or e.n % 256 == 0: e.mark()      # pieces end at multiples of their size, so that this happens
            if e.n == stops[0] and len(stops) > 2: s.store(e.n, True)           # the instructions: every conversation starts with them
            if time.time() - told > 30: say(f"reading: {e.n} of {len(ids)} tokens"); told = time.time()
        return y
    def answer(s, ids, head, R, tools, effort, must, temp, top_p, limit, alive):
        """yields what Reader yields, then ('done', statistics)"""
        c, t, np = s.c, R.t, s.np; c.temp, c.top_p = temp, top_p; open_ = [] if effort else [t["message_model"]] if tools else [t["message_model"], t["content_text"]]; full = np.array(ids + open_, np.int32); t0 = time.time(); room = s.e.most()
        if len(full) + 12 > room: raise Bad(FULL.format(room, len(full)))
        try: had = s.begin(full); s.turn = 0; limit = min(limit, s.e.PF - len(full) - 11); y = s.read(full, {head - TAIL if head - TAIL > 1000 else len(ids), len(ids)}, alive); s.turn = len(ids); t1 = time.time()
        except s.NoRoom as x: say(x); raise Bad(FULL.format(s.e.cap, len(full)))
        if tools and open_: y[t["content_thinking"]] = -1e4                      # no thinking: open an answer or a tool call right away
        if must: y[t["content_text"]] = -1e4
        r = Reader(R, None if effort else "name" if tools else "text", open_); tok = c.draw(c.dist(y)); new, out, done, short = [tok], [], False, False; c.count, c.tries, c.stop = {}, 0, False; c.seen = type(c.seen)(); c.seen.add(full.tolist()); more = c.steps(tok); END = t["content_model_end_sampling"]
        try:
            while True:
                for tok in new:
                    out.append(tok)
                    if tok == END: done = True; break
                    yield from r(tok)
                if done or len(out) >= limit: break
                alive(); s.hold(); c.left = limit - len(out)
                try: new = next(more)
                except s.NoRoom as x: say(x); new = []; short = True; break      # ends like an answer that reached its limit
        finally: s.toks = np.concatenate([full, np.array(out + new, np.int32)])[:s.e.n]      # also when the client hangs up
        if r.kind == "tool" and not done:                                        # half a command: a client that repairs the JSON would run it
            room = min(room, s.e.PF + 1); raise Bad(FULL.format(room, len(full) + len(out)) if short or len(full) + limit + 12 >= room else f"the answer reached its limit of {limit} tokens in the middle of a tool call, which is not to be run")
        dt = time.time() - t1; yield "done", dict(prompt=len(full), cached=had, new=len(out), read_s=t1 - t0, write_s=dt, reason="tool_calls" if r.calls and done else "stop" if done else "length")

class App:
    def __init__(s, a): s.a, s.lock, s.model, s.R, s.last, s.rlock = a, threading.Lock(), None, None, time.time(), threading.Lock()
    def render(s, q):
        with s.rlock: s.R = s.R or Render()
        ms, tools = q.get("messages"), q.get("tools") or []; choice = q.get("tool_choice"); e = q.get("reasoning_effort") or (q.get("reasoning") or {}).get("effort") or s.a.effort or ("low" if tools else "none")      # without any thinking it tries things out through tool calls, over and over
        if not isinstance(ms, list) or not ms: raise Bad("messages is missing")
        if e not in EFFORT: raise Bad(f"unknown reasoning_effort {e!r}")
        if choice == "none": tools = []
        ids, head = s.R(ms, tools, EFFORT[e]); size = s.size(); limit = q.get("max_completion_tokens") or q.get("max_tokens") or 1 << 30; num = lambda k, d: d if q.get(k) is None else float(q[k])
        if len(ids) + 64 > size: raise Bad(FULL.format(size, len(ids)) + (" Memory is short at the moment." if size < s.a.ctx else ""))
        return dict(ids=ids, head=head, R=s.R, tools=bool(tools), effort=EFFORT[e], must=bool(tools) and (choice == "required" or isinstance(choice, dict)), temp=num("temperature", s.a.temp), top_p=num("top_p", s.a.top_p), limit=max(1, min(int(limit), size - len(ids) - 12)))
    def size(s):
        """tokens a conversation can have now: --ctx, or less while memory is short. Agents that are told so shorten their conversation"""
        return (s.a.ctx + 15 & ~15) if not s.model else min(s.model.e.PF + 1, s.model.e.most())
    def run(s, job, alive):
        while not s.lock.acquire(timeout=1): alive()
        try:
            alive()
            if not s.model: say("loading the model"); s.model = Model(s.a)
            for kind, x in s.model.answer(**job, alive=alive):
                if kind == "done": say(f"{x['prompt']} tokens in ({x['cached']} known, {x['prompt'] - x['cached']} read in {x['read_s']:.1f}s), {x['new']} out at {x['new'] / max(x['write_s'], 1e-3):.1f} tok/s, {x['reason']}")
                yield kind, x
        finally: s.last = time.time(); s.lock.release()
    def idle(s, srv):
        """unloading means starting this program afresh on the same socket: that gives everything back to the system. Called by the thread that accepts connections and only while none is open,
        so whoever comes meanwhile waits in the socket's queue and is answered by the fresh program"""
        if not s.model or not s.a.idle or srv.busy or time.time() - s.last <= 60 * s.a.idle: return
        try: s.model.park()
        except Exception as x: say(f"could not save the state: {type(x).__name__} {x}")
        say(f"idle for {s.a.idle:g} minutes, model unloaded"); fd = srv.socket.fileno(); os.set_inheritable(fd, True); os.environ["INKLING_FD"] = str(fd); os.execv(sys.executable, [sys.executable, *sys.argv])

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"; app = None; timeout = 60
    def log_message(s, *a): pass
    def reply(s, code, x):
        b = json.dumps(x).encode(); s.send_response(code); s.send_header("Content-Type", "application/json"); s.send_header("Content-Length", str(len(b))); s.send_header("Connection", "close"); s.end_headers(); s.wfile.write(b); s.close_connection = True
    def wrong(s, m, code=400): return {"error": {"message": m, "type": "invalid_request_error" if code < 500 else "server_error", "code": "context_length_exceeded" if "maximum context length" in m else None}}
    def error(s, code, m): say(f"refused: {m}"); s.reply(code, s.wrong(m, code))
    def local(s):
        """web pages must not be able to use the model: they send an Origin, or reach us under another host name"""
        ok = "Origin" not in s.headers and (s.headers.get("Host") or "").rsplit(":", 1)[0] in ("127.0.0.1", "localhost"); ok or s.error(403, "only programs on this computer"); return ok
    def do_GET(s):
        if not s.local(): return
        if s.path.rstrip("/") == "/v1/models": return s.reply(200, {"object": "list", "data": [{"id": NAME, "object": "model", "created": 0, "owned_by": "local", "context_length": s.app.a.ctx}]})
        s.reply(200, {"status": "ok", "loaded": bool(s.app.model)}) if s.path == "/health" else s.reply(404, {"error": {"message": "not found"}})
    def do_POST(s):
        if not s.local(): return
        if s.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"): return s.reply(404, {"error": {"message": "only /v1/chat/completions"}})
        try: q = json.loads(s.rfile.read(int(s.headers.get("Content-Length") or 0))); job = s.app.render(q)
        except Bad as x: return s.error(400, str(x))
        except (ValueError, KeyError, TypeError, AttributeError) as x: return s.error(400, f"request not understood: {type(x).__name__} {x}")
        s.close_connection = True; stream = bool(q.get("stream")); base = {"id": "chatcmpl-" + uuid.uuid4().hex[:20], "created": int(time.time()), "model": NAME}; beat = [time.time()]
        def send(x): s.wfile.write(b"data: " + (x if isinstance(x, bytes) else json.dumps(x, ensure_ascii=False).encode()) + b"\n\n"); s.wfile.flush(); beat[0] = time.time()
        def chunk(d, why=None): send({**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": d, "finish_reason": why}]})
        def alive():
            if select.select([s.connection], [], [], 0)[0] and not s.connection.recv(1, socket.MSG_PEEK): raise Gone
            if stream and time.time() - beat[0] > 5: chunk({"content": ""})      # while a long text is read: OpenCode gives up after 15 minutes without a chunk, and comments may not count
        text, think, calls, st = [], [], [], None
        try:
            if stream: s.send_response(200); s.send_header("Content-Type", "text/event-stream"); s.send_header("Cache-Control", "no-cache"); s.send_header("Connection", "close"); s.end_headers(); chunk({"role": "assistant", "content": ""})
            for kind, x in s.app.run(job, alive):
                if kind == "done": st = x
                elif kind == "call": calls.append({"id": x[1], "type": "function", "function": {"name": x[2], "arguments": ""}}); stream and chunk({"tool_calls": [{"index": x[0], **calls[-1]}]})
                elif kind == "args": calls[-1]["function"]["arguments"] += x; stream and chunk({"tool_calls": [{"index": len(calls) - 1, "function": {"arguments": x}}]})
                else: (think if kind == "thinking" else text).append(x); stream and chunk({"reasoning_content" if kind == "thinking" else "content": x})
            use = {"prompt_tokens": st["prompt"], "completion_tokens": st["new"], "total_tokens": st["prompt"] + st["new"], "prompt_tokens_details": {"cached_tokens": st["cached"]}}
            if stream: chunk({}, st["reason"]); send({**base, "object": "chat.completion.chunk", "choices": [], "usage": use}); send(b"[DONE]"); return
            m = {"role": "assistant", "content": "".join(text) or (None if calls else ""), **({"reasoning_content": "".join(think)} if think else {}), **({"tool_calls": calls} if calls else {})}; s.reply(200, {**base, "object": "chat.completion", "choices": [{"index": 0, "message": m, "finish_reason": st["reason"]}], "usage": use})
        except (Gone, BrokenPipeError, ConnectionResetError): say("the client hung up")
        except Bad as x:
            try: (say(f"refused: {x}"), send(s.wrong(str(x)))) if stream else s.error(400, str(x))
            except OSError: pass
        except Exception as x:
            import traceback; traceback.print_exc(); m = f"{type(x).__name__}: {x}"
            try: send(s.wrong(m, 500)) if stream else s.error(500, m)
            except OSError: pass

class Server(ThreadingHTTPServer):
    daemon_threads = True; request_queue_size = 16; app = None; busy = 0; count = threading.Lock()      # busy: open connections
    def process_request(s, *a):
        with s.count: s.busy += 1
        super().process_request(*a)
    def shutdown_request(s, *a):
        try: super().shutdown_request(*a)
        finally:
            with s.count: s.busy -= 1
    def service_actions(s): s.app and s.app.idle(s)                              # between two connections, at least twice a second
def main():
    p = argparse.ArgumentParser(prog="inkling serve", description=__doc__); p.add_argument("--port", type=int, default=8411); p.add_argument("--ctx", type=int, default=131072, help="most tokens a conversation can have, up to 262144; memory is taken as it grows, 17 KB per token"); p.add_argument("--idle", type=float, default=15, help="minutes without requests before the model leaves memory; 0: never")
    p.add_argument("--effort", choices=EFFORT, help="thinking, when the client does not say (default: low with tools, else none)"); p.add_argument("--temp", type=float, default=0.7); p.add_argument("--top-p", type=float, default=0.95); p.add_argument("--seed", type=int); p.add_argument("--npu-only", action="store_true", help="leave the GPU alone: slow, at most 8,192 tokens"); a = p.parse_args()
    if a.npu_only: a.ctx = min(a.ctx, 8192)
    if not 1025 <= a.ctx <= 262144: p.error("--ctx must be between 1025 and 262144")
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0)); fd = os.environ.pop("INKLING_FD", None)
    if not fd: os.nice(5)
    app = Handler.app = App(a); srv = Server(("127.0.0.1", a.port), Handler, bind_and_activate=False); srv.app = app
    if fd: srv.socket.close(); srv.socket = socket.socket(fileno=int(fd)); srv.server_address = srv.socket.getsockname(); srv.server_name, srv.server_port = "127.0.0.1", a.port
    else:
        try: srv.server_bind(); srv.server_activate()
        except OSError as x: sys.exit(f"port {a.port}: {x.strerror}. Is inkling serve running already?")
        say(f"http://127.0.0.1:{a.port}/v1, model {NAME}, {a.ctx} tokens of context. It loads with the first request. Ctrl-C stops it.")
    try: srv.serve_forever()
    except KeyboardInterrupt: print(file=sys.stderr); os._exit(0)
if __name__ == "__main__": main()
