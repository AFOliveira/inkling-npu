# findings 1 and 7: a long request whose instructions are on disk while memory is short. Does loading them give the room back that begin() has just made, and what does the client get?  r_restore.py [tokens]
exec(open("/home/afonso/inkling-npu/exp/pmu/r_stub.py").read()); N = int(sys.argv[1]) if len(sys.argv) > 1 else 90000
def case(free, room=None, others=lambda t: 0, n=N, stream=True, name=""):
    """free: GB available when the long request comes in; room: tokens the caches have room for by then"""
    made.clear(); [os.remove(T + "/cache/sessions/" + f) for f in os.listdir(T + "/cache/sessions")]; gpu.available = lambda: 60 << 30
    with contextlib.redirect_stderr(io.StringIO()) as log:
        app, port = server(); I = sys_(words(2500, 77)); post(port, I + user("one")); e = made[0]; post(port, user(words(3000, 5))); M = app.model
        if room: [e.move(v, room) for v in range(8)]; e.cap = room
        q = I + user(words(n // 4, 9)); L = len(app.R(q, [], 0.)[0]) + 2; q = I + user(words(n // 4 + (n - L) // 4 - 8, 9)); L = len(app.R(q, [], 0.)[0]) + 2; memory(e, free, others); most = e.most(); e.sizes.clear(); t = e.L.t; r = post(port, q, stream=stream); t = e.L.t - t
        r2 = post(port, q, stream=stream); err = r[2] or {}
    print(f"{name or f'{free:.2f} GB free'}, room for {room or 4096 if room else e.sizes and '4,096-16,384'}, most() {most}: request of {L} tokens -> status {r[0]}, {'answered, %d known' % known(r)[1] if not err else err.get('type') + ': ' + err['message'][:75]}; read for {t:.0f} s up to {e.n if err else L}; sizes {[c for _, c in e.sizes][:3]}..{[c for _, c in e.sizes][-1:]} ({len(e.sizes)}); least free {e.L.low / GB:.2f} GB; asked again: {(r2[2] or {}).get('message', 'answered')[:52]}", flush=True); return bool(err) and err.get("type") == "server_error"
bad = 0
for free in (4.55, 4.60, 4.65, 4.70, 4.75, 5.0, 6.0): bad += case(free)
for free in (4.80, 5.00): bad += case(free, others=lambda t: .5 * min(1, t / 300), name=f"{free:.2f} GB free, others take 0.5 GB in 5 min")
for free, n in ((3.0 * 1.073741824, 100000), (2.5 * 1.073741824, 88000)): bad += case(free, room=102400, n=n)
bad += case(4.60, stream=False, name="4.60 GB free, not streamed"); print(f"{bad} requests ended with server_error after there had been room for them"); bye(bad > 0)
