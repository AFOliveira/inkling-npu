# is a long context any use? One real text (English, then Python source) read once up to the largest length; at every length questions about facts hidden so far, answered directly and with short thinking,
# and the loss of the last 2,048 tokens there against the same tokens read with only 4,096 tokens before them. Runs alone, takes minutes. args: lengths,..
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"; import sys, time, copy, collections; sys.path[:0] = ["src", "exp"]; import numpy as np, chat; from gpu import open_engine
Ns = sorted(map(int, sys.argv[1].split(","))); L = "/usr/lib/python3.12/"; t0 = time.time(); e = open_engine("models/i4cw", Ns[-1] + 4096, verbose=False, win=4096); c = chat.Chat(e, temp=0, effort="low"); pc = time.perf_counter
FACTS = [(2000, "The locker code of Marta Figueira is 7341.", "What is the locker code of Marta Figueira?", "7341"), (9000, "The meeting with the Oslo team was moved to Thursday at 14:20.", "To when was the meeting with the Oslo team moved?", "14:20"),
  (18000, "# note: the release of the tool 'Pelican' is blocked by ticket QX-5582", "Which ticket blocks the release of the tool 'Pelican'?", "5582"), (29000, "# the spare key of the boathouse is under the blue flowerpot", "Where is the spare key of the boathouse?", "flowerpot"),
  (44000, "def quarantine_ratio(n):\n    return n * 0.0375 + 11", "Which two constants does the function quarantine_ratio use?", "0.0375"), (58000, "# contact for the billing exporter: Ingrid Solheim, room 4.117", "Who is the contact for the billing exporter?", "Solheim"),
  (85000, "# the staging database was renamed from 'heron' to 'cormorant'", "What is the staging database called now?", "cormorant"), (112000, "MAX_RETRY_WINDOW_SECONDS = 2719", "What is the value of MAX_RETRY_WINDOW_SECONDS?", "2719")]
P = open("cache/long.txt").read() + "\n\n" + "\n\n".join(f"# file: {f}\n" + open(L + f).read() for f in "argparse.py inspect.py typing.py tarfile.py pydoc.py doctest.py pickletools.py _pyio.py subprocess.py difflib.py enum.py mailbox.py locale.py ipaddress.py pdb.py pickle.py ast.py".split())
ids = c.text(P); head = c.msg("system", "Thinking effort level: 0.2") + [c.t["message_user"], c.t["content_text"]] + c.text("Document:\n"); doc = list(head); at = 0
for p, f, _, _ in FACTS:
    k = p - len(doc)
    while k and "\n" not in c.T.decode([ids[at + k - 1]]): k -= 1          # at the end of a line
    doc += ids[at:at + k] + c.text(f + "\n"); at += k
doc += ids[at:at + Ns[-1]]; assert len(doc) >= Ns[-1], len(doc); print(f"start {time.time()-t0:.0f} s; text of {len(doc)} tokens", flush=True); END = c.t["content_model_end_sampling"]
def nll(a, b):
    """loss of tokens a+1 .. b, whose inputs a .. b - 1 are read now"""
    out = []
    while a < b:
        n = min(256, b - a); t = e.start(doc[a:a + n]); e.finish(t, n)
        for i in range(0, n, 8): m = min(8, n - i); e.head(i, m); y = np.tanh(e.LG[:m, :200058].astype(np.float64) / 30) * 30; out += [float(np.logaddexp.reduce(y[j]) - y[j, doc[a + i + j + 1]]) for j in range(m) if a + i + j + 1 < len(doc)]
        e.commit(n); a += n
    return np.array(out)
def ask(q, think):
    ids = c.text(f"\n\nAnswer from the document above, briefly. {q}") + [c.t["end_message"]] + ([] if think else [c.t["message_model"], c.t["content_text"]]); c.seen = chat.Repeats(); c.seen.add(doc[max(0, p - 20000):p] + ids); t = pc(); y = [c.draw(c.dist(e.prefill(ids, raw=True)))]; t1 = pc(); c.left = 700 if think else 60; more = c.steps(y[0])
    while y[-1] != END and len(y) < (700 if think else 60): c.left = 700 - len(y); new = next(more); new = new[:new.index(END) + 1] if END in new else new; y += new
    return c.T.decode(y).strip(), len(y), (len(y) - 1) / max(pc() - t1, 1e-3), y[-1] == END
p = 0; deep = {}
for N in Ns:
    t = pc(); a = p; e.prefill(doc[p:N - 2048]); p = N - 2048; dt = pc() - t; deep[N] = nll(p, N - 1); e.prefill(doc[N - 1:N]); p = N; e.mark(); print(f"\n== {N} tokens: read {a}..{N - 2048} in {dt:.0f} s ({(N - 2048 - a) / dt:.0f} tok/s); loss of the last 2,048: {deep[N].mean():.3f}; {int(next(l for l in open('/proc/meminfo') if l.startswith('MemAvailable')).split()[1]) / 1048576:.1f} GB of memory free", flush=True)
    for think in (0, 1):
        ok = 0; k = 0; v = []
        for d, _, q, r in FACTS:
            if d > N - 500: continue
            y, n, speed, done = ask(q, think); e.rewind(p); k += 1; ok += r in y; v.append(speed); print(f"  {'thinking' if think else 'direct  '} fact at {d}: {'found ' if r in y else 'MISSED'} {n} tokens{'' if done else ' (cut off)'}  {y[-110:]!r}", flush=True)
        print(f"  {'thinking' if think else 'direct'}: {ok} of {k}, {np.median(v):.0f} tok/s", flush=True)
for N in Ns:
    e.reset(); a = N - 2048 - 4096; e.prefill(doc[a:N - 2048]); s = nll(N - 2048, N - 1); d = deep[N] - s; print(f"loss of the 2,048 tokens before {N}: {deep[N].mean():.3f} with everything before them, {s.mean():.3f} with only 4,096: {d.mean():+.3f} ±{d.std() / len(d) ** .5 * 2:.3f}", flush=True)
