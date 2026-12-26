# a cache that grows (D_small: starts at 1,024 tokens) against the fixed one of src/: same logits and same saved states to the bit, also after going back, loading, and when memory runs out
exec(open("exp/pmu/d_lib.py").read()); t0 = pc(); bad = 0; from tokenizers import Tokenizer; q = Tokenizer.from_file("models/src/tokenizer.json").encode(open("/usr/lib/python3.12/argparse.py").read()).ids; rng = np.random.default_rng(1)
S = load("src"); E = grown("D_small", 49152); G = type(E).fit.__globals__; real = G["available"]; caps = []
def say(name, ok): global bad; bad += not ok; print(f"{pc()-t0:5.1f} s  {name:88} {'same' if ok else 'DIFFERENT'}   (room for {E.cap})", flush=True)
def go(e, p, sizes):                                                        # reads the text from where e is up to p in pieces of these sizes, and returns the logits of the last token of each
    y = []; k = 0
    while e.n < p: n = min(sizes[k % len(sizes)], p - e.n); k += 1; y.append(e.forward(q[e.n:e.n + n], raw=True).copy())
    return y
def tail(e, p):                                                             # 24 tokens in batches of 8 and singly: logits; then back to p
    e.mark(); y = [e.check(q[9000:9008]).copy()]; e.commit(8); y += [e.forward([t], raw=True).copy() for t in q[9008:9012]]; y.append(e.check(q[9012:9024]).copy()); e.rewind(p); return y
same = lambda a, b: len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))
def state(e, p): e.mark(); f = io.BytesIO(); e.save(f, p); return f.getvalue()
S.reset(); E.reset(); E.fit(1); assert E.cap == 1024 or E.cap < 49152, E.cap
if E.cap != 1024: [E.move(v, 1024) for v, x in enumerate(E.kv) if x[3]]; E.cap = 1024
say("1,015 tokens, before growing", same(go(S, 1015, [250]), go(E, 1015, [250]))); c0 = E.cap
a, b = tail(S, 1015), tail(E, 1015); say(f"guesses across the first limit ({c0} -> {E.cap}), then back", same(a, b)); assert E.cap > 1024
say("read on in odd pieces past 4,096", same(go(S, 4600, [256, 256, 13, 256])[-1:], go(E, 4600, [256, 256, 13, 256])[-1:])); assert E.cap >= 4600
fs, fe = state(S, 4600), state(E, 4600); say(f"saved states ({len(fs)/1e6:.0f} MB), size() right: {E.size(4600) == len(fe)}", fs == fe and E.size(4600) == len(fe)); ref = tail(S, 4600); say("24 more tokens", same(ref, tail(E, 4600)))
# out of memory: the limit first, then the driver in the middle of growing
G["available"] = lambda: 2 << 30; ok = 0
try: E.fit(20000)
except R_.NoRoom as x: ok = 1; print("        ", x)
say("too little memory is reported, conversation goes on", ok and same(ref, tail(E, 4600))); G["available"] = real; most = E.most(); say(f"most() with real memory: {most}, with 3.2 GB: {(G.__setitem__('available', lambda: int(3.2 * 2**30)), E.most())[1]}", True); m = E.most()
try: E.fit(m); ok = E.cap >= m
except R_.NoRoom as x: ok = 0; print("        ", x)
say("what most() promises can be had", ok); G["available"] = real; E.reset(); [E.move(v, 8192) for v, x in enumerate(E.kv) if x[3]]; E.cap = 8192; E.restore(io.BytesIO(fs), 4600); buf, k = E.buf, [0]
def fails(*a, **kw):
    k[0] += 1; assert k[0] != 8, "injected"; return buf(*a, **kw)
E.buf = fails; ok = 0
try: E.fit(E.cap + 1)
except R_.NoRoom as x: ok = 1; print("        ", x)
E.buf = buf; sizes = sorted({x[2] for x in E.kv if x[3]}); say(f"driver out of memory at the 4th layer visit: sizes now {sizes}", ok and len(sizes) == 2 and same(ref, tail(E, 4600))); E.fit(E.cap + 1); say("then it grows after all", len({x[2] for x in E.kv if x[3]}) == 1 and same(ref, tail(E, 4600)))
# going back after other text, loading into small and large caches, shrinking
E.prefill(q[2000:2200]); E.rewind(4600); say("other text, back to the mark", same(ref, tail(E, 4600))); G["available"] = lambda: 5 << 30; c1 = E.cap
if c1 - 8192 < 32768: G["available"] = real; E.fit(42000); G["available"] = lambda: 5 << 30; c1 = E.cap
E.fit(4700); G["available"] = real; say(f"shrunk while memory is short ({c1} -> {E.cap})", E.cap < c1 and same(ref, tail(E, 4600)))
E.reset(); [E.move(v, 1024) for v, x in enumerate(E.kv) if x[3]]; E.cap = 1024; f = io.BytesIO(fs); E.restore(f, 4600); say("state saved by src/ loaded into small caches and saved again: the same file", state(E, 4600) == fs); say("24 more tokens", same(ref, tail(E, 4600)))
g = np.frombuffer(state(E, 4600), np.uint8); d = np.flatnonzero(g != np.frombuffer(fs, np.uint8)); o = 3 * sum(w for _, w in E.past); where = set()
for x in E.pieces(4600):                                                    # which positions of the last block differ after those 24 tokens (slots nobody reads: the next token writes them first)
    k = d[(d >= o) & (d < o + x[1])] - o; last = k // 2112 == x[1] // 2112 - 1; where |= {("last block" if l else "ELSEWHERE") for l in last}; tail_ = k[last] % 2112; where |= {f"scale of {4592 + int(j - 2048) // 4}" for j in tail_[tail_ >= 2048]}; o += x[1]
say(f"after them only unread slots differ: {sorted(where)}", not any("ELSE" in w or (w.startswith("scale") and int(w.split()[-1]) < 4600) for w in where) and not (d < 3 * sum(w for _, w in E.past)).any())
S.reset(); S.restore(io.BytesIO(fe), 4600); say("state saved here loaded by src/", same(ref, tail(S, 4600)))
print(f"{'all the same' if not bad else str(bad) + ' DIFFERENT'}, {pc()-t0:.0f} s; marks kept: {len(E.marks)}")
