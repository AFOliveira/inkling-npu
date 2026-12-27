"""Chat with Inkling 2 Mini on this laptop's GPU.  inkling "question"   |   inkling   (interactive; /reset, /quit)"""
import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse, signal, sys, threading, time, numpy as np
from tokenizers import Tokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from runtime import LIB, NoMemory, NoRoom; from gpu import open_engine
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOST = 262144                                    # context at most on the GPU: 4.4 GB of caches. The model itself goes up to 1,048,576
EFFORT = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "max": 0.99}
# how often a guess is right given the draft's confidence, and (each engine knows) the cost of checking n tokens relative to running one
CALIB = (0, .5, .75, .85, .93, .97, 1.), (.03, .25, .36, .55, .70, .90, .98)
class Repeats:
    """Much of what a model writes about code is already in the conversation. Finds the latest tokens there and says what followed: guesses that cost nothing"""
    RIGHT = np.interp(np.arange(65), (3, 5, 7, 10, 16, 32, 64), (.65, .69, .81, .91, .95, .98, .99))      # how often the next token is the same, given how many before it were (measured, exp/pmu/m34_look.py)
    def __init__(s): s.h, s.at = [], {}
    def add(s, toks):
        for t in toks:
            s.h.append(t)
            if len(s.h) >= 3: s.at.setdefault(tuple(s.h[-3:]), []).append(len(s.h))
    def find(s, extra, most):
        """what followed the longest match with the conversation + `extra`: (tokens, for each the chance that it is right if those before it are)"""
        h, best, to = s.h, 2, 0; n0 = len(h); h.extend(extra); n = len(h)
        for i in reversed(s.at.get(tuple(h[-3:]), [])[-17:]):
            m = 3
            while m < 64 and i > m and h[i - 1 - m] == h[n - 1 - m]: m += 1
            if m > best and i < n: best, to = m, i
        g = h[to:to + most] if best > 2 else []; del h[n0:]; return g, s.RIGHT[np.minimum(best + np.arange(len(g)), 64)]
class Chat:
    EDGE, LEARN, HOPE = 1., .05, .7              # repeated text alone, without the draft, from this multiple of the draft's rate on; how fast trust in it changes
    def __init__(s, engine, system="", effort="none", temp=0.7, top_p=0.95, seed=None, guess=True):
        s.guess, s.t1, s.cs, s.count = guess, engine.T1, 1., {}; s.td = engine.DRAFT
        s.e, s.T, s.system, s.effort, s.temp, s.top_p, s.rng = engine, Tokenizer.from_file(ROOT + "/models/src/tokenizer.json"), system, EFFORT[effort], temp, top_p, np.random.default_rng(seed)
        s.t = {k: s.T.token_to_id(f"<|{k}|>") for k in ("message_system", "message_user", "message_model", "content_text", "content_thinking", "end_message", "content_model_end_sampling")}; assert None not in s.t.values(); s.busy = s.stop = False; s.left = 1 << 30; s.reset()
    def reset(s): s.e.reset(); s.pending, s.fresh, s.seen = [], True, Repeats()
    def text(s, x):                                                # typed text is never read as control tokens
        s.T.encode_special_tokens = True; ids = s.T.encode(x, add_special_tokens=False).ids; s.T.encode_special_tokens = False; return ids
    def msg(s, role, x): return [s.t["message_" + role], s.t["content_text"], *s.text(x), s.t["end_message"]]
    def prompt(s, user):
        head = (s.msg("system", s.system) if s.system else []) + s.msg("system", f"Thinking effort level: {s.effort or 0}") if s.fresh else []; return head + s.msg("user", user) + ([] if s.effort else [s.t["message_model"], s.t["content_text"]])   # effort none: open the answer directly, or the model thinks anyway
    def dist(s, raw):
        """(token ids, probabilities) the next token is drawn from: the soft-capped logits after temperature and top-p"""
        k = 1 if s.temp <= 0 else 256; ids, v = np.zeros(k, np.int32), np.zeros(k, np.float32); LIB.top16(raw.ctypes.data, len(raw), k, ids.ctypes.data, v.ctypes.data)
        if k == 1: return ids, np.ones(1)
        v = np.tanh(v.astype(np.float64) / 30) * 30; p = np.exp((v - v[0]) / s.temp); p /= p.sum(); n = int(np.searchsorted(np.cumsum(p), s.top_p)) + 1; return ids[:n], p[:n] / p[:n].sum()
    def draw(s, d): return int(d[0][0]) if len(d[0]) == 1 else int(s.rng.choice(d[0], p=d[1]))
    def pick(s, ids, v):                                           # a guess, and the distribution it was drawn from
        if s.temp <= 0: return int(ids[0]), None
        p = np.exp((v.astype(np.float64) - v[0]) / s.temp); p /= p.sum(); return int(s.rng.choice(ids, p=p)), (ids, p)
    def judge(s, d, tok, q):
        """rejection sampling: keep the guess, or return a replacement. Either way the token follows the main model's distribution d exactly."""
        i = np.flatnonzero(d[0] == tok); pt = float(d[1][i[0]]) if len(i) else 0.
        if q is None: return None if pt == 1 else int(d[0][0])
        if s.rng.random() * q[1][q[0] == tok][0] < pt: return None
        o = {int(a): b for a, b in zip(*q)}; r = np.maximum(d[1] - np.array([o.get(int(a), 0.) for a in d[0]]), 0); return s.draw((d[0], r / r.sum())) if r.sum() > 0 else s.draw(d)
    def steps(s, last):
        """after token `last` (not yet run): yields lists of new tokens; the last one of each list has not been run yet. Guesses come from the draft model and from repeated text.
        How many are checked may depend on the tokens before a guess but never on the guess itself: otherwise judge() would no longer follow the main model's distribution exactly."""
        e = s.e; sizes = {**dict(enumerate(e.COST, 1)), **e.WIDE}; cost = np.interp(np.arange(max(sizes) + 1), list(sizes), list(sizes.values())); most = len(cost) - 2; END = s.t["content_model_end_sampling"]
        wait = pause = 0; gain = .3; td = e.DRAFT; rate = 1.5; trust = 1.; s.seen.add([last])      # gain: running average, in single steps, of what a draft saved. rate: tokens per single step's time with drafts. trust: how repeated text does against what was expected
        def best(S, P, n, td):                                     # n tokens so far, S of them expected to stay, then guesses with these chances: how many to add, and the rate
            v = (S + np.concatenate([[0], np.cumprod(P).cumsum()])) / (cost[n:n + len(P) + 1] * s.cs + td); k = int(v.argmax()); return k, v[k]
        while True:
            t0 = time.perf_counter(); room = min(most, s.left - 1, e.PF - e.n - 1) if s.guess else 0; g, src, tried = [], [], False
            if room > 0:
                r, P = s.seen.find([], room); k, v = best(1, P * trust, 1, 0); tried = bool(e.draft and wait == 0 and e.PF - e.n > 8 and (k == 0 or v < rate * s.EDGE)); wait = max(0, wait - 1)
                one = lambda t: (t, None if s.temp <= 0 else (np.array([t]), np.ones(1)))
                if tried:
                    S, now = 1., 1.
                    def pick(ids, v):
                        nonlocal S, now
                        if len(g) >= room: return None
                        c = float(np.interp(1 / np.exp(v - v[0]).sum(), *CALIB)); r, P = s.seen.find([t for t, _ in g], 1); copy = len(r) and P[0] * trust > c; c = P[0] * trust if copy else c
                        if best(S, np.r_[now * c, np.full(max(0, len(e.COST) - 2 - len(g)), max(c, s.HOPE))], len(g) + 1, s.td)[0] == 0: return None      # later guesses count as at least HOPE
                        now *= c; S += now; g.append(one(r[0]) if copy else s.pick(ids, v)); src.append(copy); return g[-1]
                    out, _ = e.draft.guess(last, pick, lambda c: False); td = s.td = (time.perf_counter() - t0) / s.t1
                    if len(g) == len(e.COST) - 1 and room > len(g):         # all of the draft used: does repeated text go on from there?
                        r, P = s.seen.find([t for t, _ in g], room - len(g)); P = P * trust
                        if len(r): P[0] *= now; k, _ = best(S, P, len(g) + 1, td); g += map(one, r[:k]); src += [True] * k
                elif k and v > 1.05 / s.cs: g = [*map(one, r[:k])]; src = [True] * k
            n = len(g) + 1; t1 = time.perf_counter()
            if n == 1: new = [s.draw(s.dist(e.forward([last], raw=True)))]; s.t1 += .1 * (time.perf_counter() - t1 - s.t1)
            else:
                y = e.check([last] + [t for t, _ in g]); new = []
                for i, (tok, q) in enumerate(g):
                    r = s.judge(s.dist(y[i]), tok, q)
                    if src[i]: trust = min(1, trust + s.LEARN * ((r is None) - trust))
                    if r is not None: new.append(r); break
                    new.append(tok)
                    if tok == END: break
                else: new.append(s.draw(s.dist(y[len(g)])))
                e.commit(len(new)); s.cs += .1 * ((time.perf_counter() - t1) / s.t1 / cost[n] - s.cs)
            if tried: won = len(new) - (cost[n] * s.cs if n > 1 else 1) - td; rate += .2 * (len(new) / (cost[n] + td) - rate); gain += .2 * (won - gain); pause = 0 if gain > 0 or won > 1 else min(32, 2 * pause or 2); wait = pause      # not paying off: try less and less often, until it clearly does once
            s.count[n] = s.count.get(n, 0) + 1; s.tries += tried; s.seen.add(new); last = new[-1]; yield new
    def reply(s, user, max_new=1024):
        """yields (kind, text) with kind 'thinking' or 'text'; statistics are left in s.stats"""
        had = len(s.pending[:1]); before = s.pending; ids = before + s.prompt(user); room = s.e.PF + 1 - s.e.n; END = s.t["content_model_end_sampling"]
        if len(ids) + 8 > room: raise RuntimeError(f"context full ({s.e.n} of {s.e.PF + 1} tokens used, this message needs {len(ids)}): /reset to start over")
        s.e.fit(s.e.n + len(ids) + 8); s.pending = []; s.short = None; s.stop = False      # nothing has changed yet if there is not enough memory
        t0 = time.time(); e = s.e; start = e.n; k = 0
        while len(ids) - k > e.BATCH + 8 and not s.stop: e.forward(ids[k:k + e.BATCH], False); k += e.BATCH
        if s.stop:                                                           # stopped while reading: as if nothing had been asked, or, if the caches cannot go back that far, the message ends here
            if e.reach(start) == start: e.rewind(start); s.pending = before
            else: s.seen.add(ids[had:k]); s.fresh = False; s.pending = [s.t["end_message"]]
            s.stats = dict(prompt=k, prefill_s=time.time() - t0, new=0, tok_s=0, ctx=e.n, done=False); return
        s.fresh = False; s.seen.add(ids[had:]); first = s.draw(s.dist(e.prefill(ids[k:], raw=True))); t1 = time.time(); kind, buf, shown, n, done = "text", [], "", 0, False; limit = min(max_new, room - len(ids) - 1); more = s.steps(first); new = [first]; s.count, s.tries = {}, 0
        while True:
            for tok in new:
                n += 1
                if tok == END: done = True; break
                if tok in (s.t["content_thinking"], s.t["content_text"]): kind, buf, shown = ("thinking" if tok == s.t["content_thinking"] else "text"), [], ""
                elif tok == s.t["end_message"]: yield kind, "\n"
                elif tok != s.t["message_model"]:
                    buf.append(tok); full = s.T.decode(buf)
                    if not full.endswith("\ufffd"): yield kind, full[len(shown):]; shown = full
            if done or n >= limit or s.stop: break
            s.left = limit - n
            try: new = next(more)
            except NoRoom as x: s.short = str(x); break
        s.pending = [new[-1]] + ([] if done else [s.t["end_message"], END])          # the newest token has not been run yet; an answer cut short is closed for the next question
        dt = time.time() - t1; s.stats = dict(prompt=len(ids), prefill_s=t1 - t0, new=n, tok_s=n / dt if dt else 0, ctx=s.e.n, done=done)
def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("question", nargs="*"); p.add_argument("--effort", choices=EFFORT, default="none", help="how much the model thinks before answering (default none: answers directly; thinking costs about 0.05 s per token)")
    p.add_argument("--system", default=""); p.add_argument("--temp", type=float, default=0.7); p.add_argument("--top-p", type=float, default=0.95); p.add_argument("--max", type=int, default=1024, help="most new tokens per answer"); p.add_argument("--ctx", type=int, help=f"most tokens a conversation can have, up to {MOST} (default 131072); memory is taken as it grows, 17 KB per token. With --npu-only up to 8192 (default 4096)"); p.add_argument("--seed", type=int); p.add_argument("--npu-only", action="store_true", help="leave the GPU alone (slower)"); p.add_argument("--no-guess", action="store_true", help="one token at a time, without the draft model"); a = p.parse_args()
    most = 8192 if a.npu_only else MOST; a.ctx = a.ctx or (4096 if a.npu_only else 131072)
    if not 1025 <= a.ctx <= most: p.error(f"--ctx must be between 1025 and {most}")
    os.nice(5)
    try: engine = open_engine(ROOT + "/models/i4cw", a.ctx, not a.npu_only)
    except NoMemory as x: sys.exit(str(x))
    tty = sys.stdout.isatty(); dim, off = ("\033[2m", "\033[0m") if tty else ("", ""); c = Chat(engine, a.system, a.effort, a.temp, a.top_p, a.seed, not a.no_guess); signal.signal(signal.SIGINT, lambda *_: setattr(c, "stop", True) if c.busy else (_ for _ in ()).throw(KeyboardInterrupt()))
    def ask(q):
        c.busy = True
        try:
            for kind, x in c.reply(q, a.max):          # thinking is dimmed on a terminal and left out of pipes
                if kind == "text" or tty: print(f"{dim}{x}{off}" if kind == "thinking" else x, end="", flush=True)
        except RuntimeError as e: print(e, file=sys.stderr); return
        finally: c.busy = False
        st = c.stats; print("" if st["done"] else f"\n[stopped: {c.short}]" if c.short else "\n[stopped]" if c.stop else "\n[stopped at the token limit, raise it with --max]", end="", file=sys.stderr); print(f"[{st['prompt']} prompt tokens in {st['prefill_s']:.1f}s, {st['new']} new at {st['tok_s']:.1f} tok/s, context {st['ctx']}/{c.e.PF + 1}]", file=sys.stderr)
    if a.question: return ask(" ".join(a.question))
    warm = threading.Thread(target=c.e.warm); warm.start()          # while the first question is being typed
    while True:
        try: q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt): print(); return
        if q in ("/quit", "/exit"): return
        if q == "/reset": warm.join(); c.reset(); continue
        if q: warm.join(); ask(q)
if __name__ == "__main__": main()
