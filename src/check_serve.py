"""inkling serve, inside one process: answers must be the same whether the conversation was in the caches, on disk, changed by the client, interrupted, or read from scratch"""
import sys, os, types; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import serve, tempfile, shutil
a = types.SimpleNamespace(ctx=8192, npu_only=False, seed=0); R = serve.Render(); M = serve.Model(a); M.dir = tempfile.mkdtemp(dir="cache"); M.files = {}; alive = lambda: None; bad = 0
doc = open("README.md").read()[:4600]; T = [{"type": "function", "function": {"name": "bash", "description": "Run a command", "parameters": {"type": "object", "required": ["command"], "properties": {"command": {"type": "string"}}}}}]
def ask(ms, tools=(), effort=.2, limit=200, stop=None):
    ids, head = R(ms, tools, effort); g = M.answer(ids, head, R, bool(tools), effort, False, 0, 1, limit, alive); text = think = ""; calls = []; st = None
    for i, (k, x) in enumerate(g):
        if stop and i == stop: g.close(); break
        if k == "text": text += x
        elif k == "thinking": think += x
        elif k == "call": calls.append(dict(id=x[1], type="function", function=dict(name=x[2], arguments="")))
        elif k == "args": calls[-1]["function"]["arguments"] += x
        else: st = x
    assert len(M.toks) == M.e.n, (len(M.toks), M.e.n); return dict(role="assistant", content=text, reasoning_content=think, tool_calls=calls), st
def same(name, ms, **k):
    global bad; x, s = ask(ms, **k); M.e.reset(); M.toks = M.toks[:0]; M.turn = 0; f, M.files = M.files, {}; y, t = ask(ms, **k); M.files = {**f, **M.files}
    strip = lambda m: (m["content"], m["reasoning_content"], [c["function"] for c in m["tool_calls"]]); ok = strip(x) == strip(y); bad += not ok; print(f"{name:44} {'same answer' if ok else 'DIFFERENT'}; {s['cached']} of {s['prompt']} tokens known ({t['cached']} the second time)  {(x['content'] or str(x['tool_calls']))[:60]!r}", flush=True)
    if not ok: print(strip(x), "\n", strip(y))
S = [dict(role="system", content="You are a coding agent. Project notes:\n" + doc)]; A = S + [dict(role="user", content="List the files here.")]
m, _ = ask(A, T); print("first answer:", str(m)[:150]); A += [m, *(dict(role="tool", tool_call_id=c["id"], content="README.md\nsrc\nmodels") for c in m["tool_calls"])] + ([] if m["tool_calls"] else [dict(role="user", content="Go on.")])
ask([dict(role="user", content="Say hi.")], effort=0.); same("after another conversation", A, tools=T)
B = [dict(x) for x in A]; B[2] = dict(role="assistant", content="Let me look at the folder first.", tool_calls=m["tool_calls"]); same("history changed by the client", B, tools=T)
ask(A + [dict(role="assistant", content="Three entries."), dict(role="user", content="Write a long story about a river.")], T, 0., 200, stop=40); same("after hanging up in the middle of an answer", A + [dict(role="assistant", content="Three entries."), dict(role="user", content="Which one is a folder of code? One word.")], tools=T, effort=0.)
shutil.rmtree(M.dir); print("all the same" if not bad else f"{bad} DIFFERENT"); sys.exit(bad > 0)
