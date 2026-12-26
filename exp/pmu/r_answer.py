# finding 10: a long answer, then a request that does not go on from it, or the idle time. Is the conversation still known when it goes on?   PATCH: changes to try
exec(open("/home/afonso/inkling-npu/exp/pmu/r_stub.py").read()); I = sys_(words(2500, 77)); sizes = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1000, 3000, 3070, 3071, 3072, 3073, 3074, 3080, 3500, 4096]
def fresh(**k):
    made.clear(); [os.remove(T + "/cache/sessions/" + f) for f in os.listdir(T + "/cache/sessions")]; app, port = server(**k); return app, port
def talk(port, A, n):
    """a few turns as an agent makes them (short answers, more text each time), the last answer has n tokens"""
    for k in range(3): r = post(port, A); A = A + bot(r[1]) + user(words(4500, 100 + k))
    r = post(port, A, most=n); return A, r
for how in ("another request in between", "15 minutes idle"):
    print(how)
    for n in sizes:
        with contextlib.redirect_stderr(io.StringIO()) as log:
            app, port = fresh(); A, r = talk(port, I + user(words(4500, 3)), n); M, e = app.model, made[0]; p, held, hi = M.turn, e.reach(M.turn) == M.turn, e.hi; out = r[3]["completion_tokens"]
            if how.startswith("another"): post(port, user("a title please"))
            else: M.park(); app.model = None; app.R = None                   # what the program does before it starts afresh; the new one knows the files only
            r2 = post(port, A + bot(r[1]) + user("go on")); r3 = known(r2)
        print(f"   answer of {out} tokens: turn began at {p}, caches written up to {hi - p} beyond it, {'still held' if held else 'NOT held'}; next message: {r3[0]} tokens, {r3[1]} known -> {r3[0] - r3[1]} to read again, {(r3[0] - r3[1]) / 230:.0f} s", flush=True)
print(f"window {made[0].win}: {40 * made[0].win * 2112 / 1e6:.0f} MB for the 40 sliding visits"); bye()
