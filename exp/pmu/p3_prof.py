# where the time between the GPU's batches goes, statement by statement, in real answers. args: version tokens prompts,.. [smallest share of a line in ms per answer]
exec(open("exp/pmu/p3_lib.py").read(), globals())
class Lines:
    """time per statement, calls included"""
    NAMES = {"steps", "guess", "block", "check", "start", "finish", "commit", "add", "forward", "dist", "judge", "pick", "best", "find", "head", "draw", "output"}
    def __init__(s): s.sum, s.cnt, s.open = {}, {}, {}
    def __call__(s, f, ev, arg):
        if not f.f_code.co_filename.startswith("split:") or f.f_code.co_name not in s.NAMES: return None
        s.open[id(f)] = [None, pc()]; return s.local
    def local(s, f, ev, arg):
        t = pc(); o = s.open.setdefault(id(f), [None, t])
        if o[0] is not None: k = (f.f_code.co_filename, f.f_code.co_name, o[0]); s.sum[k] = s.sum.get(k, 0) + t - o[1]; s.cnt[k] = s.cnt.get(k, 0) + 1
        o[0] = f.f_lineno if ev == "line" else None; o[1] = pc()
        if ev == "return": s.open.pop(id(f), None)
        return s.local
v, N, names = args[0], int(args[1]), args[2].split(","); least = float(args[3]) if len(args) > 3 else 4; med = lambda x: f"{np.median(x) * 1e3:.2f}" if len(x) else "-"
for name in names:
    e = whole(v); L = e.L; w = Watch(L, e); e.L = w; ask(e, PROMPTS[name], 12); w.rec.clear(); out, t, c = ask(e, PROMPTS[name], N); e.L = L; r = sorted((x for x in w.rec if x[0] != "submit"), key=lambda x: x[2]); gap = {}; end = kind = None
    for k, a, b, m, a2 in r:
        if end is not None: gap.setdefault(f"{kind}->{k}", []).append(max(0, a - end))
        end, kind = max(end or 0, b), k
    n = len(out) - 1; print(f"== {name}: {n} tokens at {n / t:.1f} tok/s, {sum(c.count.values())} steps, {c.tries} drafts, batches {dict(sorted(c.count.items()))}; GPU without work, median ms (times, total ms per token): " + "  ".join(f"{k} {med(x)} ({len(x)}, {sum(x) / n * 1e3:.2f})" for k, x in gap.items()), flush=True)
    s = whole(v, True); ask(s, PROMPTS[name], 12); p = Lines(); sys.settrace(p)
    try: out2, t2, c2 = ask(s, PROMPTS[name], N)
    finally: sys.settrace(None)
    print(f"   traced: {(len(out2) - 1) / t2:.1f} tok/s, same tokens {out2 == out}"); mods = {"split:" + m.__file__: m for m in (s.chat, s.rt, s.g)}; by = {}
    for (f, fn, ln), x in p.sum.items(): by.setdefault((f, fn), []).append((ln, x * 1e3, p.cnt[f, fn, ln]))
    for (f, fn), ls_ in sorted(by.items(), key=lambda x: -sum(y[1] for y in x[1])):
        print(f" {fn} ({os.path.basename(f)}): {sum(x[1] for x in ls_):.0f} ms")
        for ln, x, k in sorted(ls_):
            if x >= least: print(f"   {x:7.1f} ms = {k:5d} x {x / k:6.3f}  {mods[f].lines[ln - 1].strip()[:170]}")
