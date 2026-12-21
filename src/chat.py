"""Chat with Inkling 2 Mini on the NPU.  inkling "question"   |   inkling   (interactive; /reset, /quit)"""
import argparse, os, sys, time, numpy as np
from tokenizers import Tokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EFFORT = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "max": 0.99}
class Chat:
    def __init__(s, engine, system="", effort="none", temp=0.7, top_p=0.95, seed=None):
        s.e, s.T, s.system, s.effort, s.temp, s.top_p, s.rng = engine, Tokenizer.from_file(ROOT + "/models/src/tokenizer.json"), system, EFFORT[effort], temp, top_p, np.random.default_rng(seed)
        s.t = {k: s.T.token_to_id(f"<|{k}|>") for k in ("message_system", "message_user", "message_model", "content_text", "content_thinking", "end_message", "content_model_end_sampling")}; assert None not in s.t.values(); s.reset()
    def reset(s): s.e.reset(); s.pending, s.fresh = [], True
    def text(s, x):                                                # typed text is never read as control tokens
        s.T.encode_special_tokens = True; ids = s.T.encode(x, add_special_tokens=False).ids; s.T.encode_special_tokens = False; return ids
    def msg(s, role, x): return [s.t["message_" + role], s.t["content_text"], *s.text(x), s.t["end_message"]]
    def prompt(s, user):
        head = (s.msg("system", s.system) if s.system else []) + s.msg("system", f"Thinking effort level: {s.effort or 0}") if s.fresh else []; return head + s.msg("user", user) + ([] if s.effort else [s.t["message_model"], s.t["content_text"]])   # effort none: open the answer directly, or the model thinks anyway
    def sample(s, lg):
        if s.temp <= 0: return int(lg.argmax())
        top = np.argpartition(lg, -256)[-256:]; top = top[np.argsort(-lg[top])]; p = np.exp((lg[top] - lg[top[0]]) / s.temp); p /= p.sum(); k = int(np.searchsorted(np.cumsum(p), s.top_p)) + 1; return int(s.rng.choice(top[:k], p=p[:k] / p[:k].sum()))
    def reply(s, user, max_new=1024):
        """yields (kind, text) with kind 'thinking' or 'text'; statistics are left in s.stats"""
        ids = s.pending + s.prompt(user); s.fresh = False; s.pending = []; room = s.e.PF + 1 - s.e.n
        if len(ids) + 8 > room: raise RuntimeError(f"context full ({s.e.n} of {s.e.PF + 1} tokens used): /reset to start over")
        t0 = time.time(); lg = s.e.prefill(ids); t1 = time.time(); kind, buf, shown, n, done = "text", [], "", 0, False
        for n in range(1, min(max_new, room - len(ids) - 1) + 1):
            tok = s.sample(lg)
            if tok == s.t["content_model_end_sampling"]: s.pending, done = [tok], True; break
            if tok in (s.t["content_thinking"], s.t["content_text"]): kind, buf, shown = ("thinking" if tok == s.t["content_thinking"] else "text"), [], ""
            elif tok == s.t["end_message"]: yield kind, "\n"
            elif tok != s.t["message_model"]:
                buf.append(tok); full = s.T.decode(buf)
                if not full.endswith("\ufffd"): yield kind, full[len(shown):]; shown = full
            lg = s.e.forward([tok])
        else: s.pending = [s.t["end_message"], s.t["content_model_end_sampling"]]      # cut short: close the turn for the next question
        dt = time.time() - t1; s.stats = dict(prompt=len(ids), prefill_s=t1 - t0, new=n, tok_s=n / dt if dt else 0, ctx=s.e.n, done=done)
def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("question", nargs="*"); p.add_argument("--effort", choices=EFFORT, default="none", help="how much the model thinks before answering (default none: answers directly; thinking costs about 0.2 s per token)")
    p.add_argument("--system", default=""); p.add_argument("--temp", type=float, default=0.7); p.add_argument("--top-p", type=float, default=0.95); p.add_argument("--max", type=int, default=1024, help="most new tokens per answer"); p.add_argument("--ctx", type=int, default=4096, help="context length, up to 8192"); p.add_argument("--seed", type=int); a = p.parse_args()
    if not 1025 <= a.ctx <= 8192: p.error("--ctx must be between 1025 and 8192")
    os.nice(5); from runtime import Engine
    tty = sys.stdout.isatty(); dim, off = ("\033[2m", "\033[0m") if tty else ("", ""); c = Chat(Engine(ROOT + "/models/i4cw", a.ctx), a.system, a.effort, a.temp, a.top_p, a.seed)
    def ask(q):
        try:
            for kind, x in c.reply(q, a.max):          # thinking is dimmed on a terminal and left out of pipes
                if kind == "text" or tty: print(f"{dim}{x}{off}" if kind == "thinking" else x, end="", flush=True)
        except RuntimeError as e: print(e, file=sys.stderr); return
        st = c.stats; print("" if st["done"] else "\n[stopped at the token limit, raise it with --max]", end="", file=sys.stderr); print(f"[{st['prompt']} prompt tokens in {st['prefill_s']:.1f}s, {st['new']} new at {st['tok_s']:.1f} tok/s, context {st['ctx']}/{a.ctx}]", file=sys.stderr)
    if a.question: return ask(" ".join(a.question))
    while True:
        try: q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt): print(); return
        if q in ("/quit", "/exit"): return
        if q == "/reset": c.reset(); continue
        if q:
            try: ask(q)
            except KeyboardInterrupt: c.pending = [c.t["end_message"], c.t["content_model_end_sampling"]]; print("\n[stopped]", file=sys.stderr)
if __name__ == "__main__": main()
