# shared by the p3_b512 scripts, run inside the bench: exec(open("exp/pmu/p3_b512_lib.py").read())
# TX: a long real text: 11,137 tokens of mixed held-out text, then a story, then code. at(e, p): brings an engine to position p of it; far positions come from files made by p3_b512_state.py
import os
def text():
    f = "exp/pmu/out/p3_b512_text.npy"
    if not os.path.exists(f):
        from tokenizers import Tokenizer; T = Tokenizer.from_file("models/src/tokenizer.json"); np.save(f, np.array(sum(json.load(open("exp/pmu/held_out.json"))["ids"], []) + T.encode(open("cache/long.txt").read()).ids + T.encode(open("/usr/lib/python3.12/argparse.py").read()).ids, np.int32))
    return np.load(f).tolist()
TX = text(); FAR = 65535; STATE = "exp/pmu/out/p3_b512_state_"
def feed(e, p, size=0):
    """reads the text up to position p in pieces that end at multiples of the version's largest batch (or of `size`)"""
    size = size or e.BATCH
    while e.n < p: n = min(size - e.n % size, p - e.n); e.run(TX[e.n:e.n + n]); e.commit(n)
def own(e):
    """memory that grow() gives back must not be freed again when the bench drops the version"""
    e.free = lambda x: (x in e.mine and e.mine.remove(x), base.L.g_free(x))
def at(e, p, fresh=False):
    own(e)
    if e.PF < FAR and p + 1100 > e.PF: e.PF = FAR
    if getattr(e, "read", 0) == p and not fresh: e.reset(); e.n = p; return
    fs = [q for q in (int(f.split("_")[-1].split(".")[0]) for f in glob.glob(STATE + "*.bin")) if q <= p]; q = max(fs, default=0); e.reset(); e.fit(p + 1100)
    if q:
        with open(f"{STATE}{q}.bin", "rb") as h: e.restore(h, q)
    feed(e, p); e.read = p; e.hi = p
