# a saved state that is cut short (no fsync before the rename): what does the next request that needs it get? The draft model's part has its real size and its real restore(). REV=folder of the version
exec(open("/home/afonso/inkling-npu/exp/pmu/r_s3.py").read()); Stub.draft_ = True; import io, glob; log = io.StringIO(); sys.stderr = log
I = sys_(words(7000, 77)); A = I + user(words(3000, 5)); app, port = server(); post(port, A); post(port, user("A title, please.")); M = app.model; F = max(M.files, key=lambda f: len(M.files[f])); F0 = next(f for f in M.files if f != F); good = {f: open(f, "rb").read() for f in (F, F0)}
def tail(): return 8 + 4 * runtime.H + sum(t.byte_size for a in M.e.draft.kv for t in a)
print(f"== {VERSION}: files of {sorted(len(t) for t in M.files.values())} tokens; the draft model's part is {tail():,} bytes; sizes as size() says: {all(len(good[f]) == 8 + 4 * len(M.files[f]) + M.e.size(len(M.files[f])) for f in good)}")
def case(name, which, size, ask):
    for g in glob.glob(T + "/cache/sessions/*"): os.remove(g)
    for f in good: open(f, "wb").write(good[f][:size] if f == which else good[f])
    app.model = None; post(port, user("Load the model, please.")); print(f"{name}: listed after a restart: {which in app.model.files}")
    for k in (1, 2):
        log.truncate(0); log.seek(0); n0 = app.model.e.runs; code, text, err, use = post(port, ask[k - 1]); print(f"   request {k}: status {code}, " + (f"error {err['message'][:90]!r}" if err else f"answered, {use['prompt_tokens_details']['cached_tokens']} of {use['prompt_tokens']} known, right: {text == WANT[k - 1]}") + f"; file listed {which in app.model.files}, on disk {os.path.exists(which)}, whole {os.path.exists(which) and open(which, 'rb').read() == good[which]}", flush=True)
B = [A, A + bot("Yes.") + user("Go on.")]; N = [I + user("First new conversation."), I + user("Second new conversation.")]
def fresh(q):
    M = app.model; f, M.files = M.files, {}; M.e.reset(); M.toks = M.toks[:0]; M.turn = 0; st, M.store = M.store, lambda *a: None; r = post(port, q)[1]; M.store = st; M.files = f; M.turn = 0; return r
for L_, which, ask in (("conversation", F, B), ("instructions", F0, N)):
    WANT = [fresh(q) for q in ask]; n = len(good[which]); t = tail()
    for name, size in (("whole", n), ("cut in the draft's last matrix", n - 5000), ("cut in the middle of the draft's part", n - t // 2), ("cut right before the draft's part", n - t), ("cut in the caches", n - t - 100000), ("cut in the list of tokens", 8 + 2 * int(np.frombuffer(good[which][:8], np.int64)[0]))): case(f"{L_}, {name}", which, size, ask)
