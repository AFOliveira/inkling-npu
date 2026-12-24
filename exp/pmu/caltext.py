# calibration text for gptq.py: Portuguese, English, code from the system's own documentation, and a few of the model's chat answers -> token ids. Nothing of it is in the test texts (m17)
import numpy as np, json, glob, re, random
from tokenizers import Tokenizer
tk = Tokenizer.from_file("models/src/tokenizer.json"); random.seed(1); T = []; strip = lambda s: re.sub(r"\n\s*\n+", "\n\n", re.sub(r"[ \t]+", " ", re.sub(r"<[^>]+>", " ", s))).strip()
def rd(f):
    try: return open(f, errors="ignore").read()
    except OSError: return ""
def take(fs, n, k, clean=False, least=1500):
    random.shuffle(fs); m = 0
    for f in fs:
        s = strip(rd(f)) if clean else rd(f)
        if len(s) > least and m < n: o = random.randrange(max(1, len(s) - k)); T.append(tk.encode(s[o:o + k]).ids); m += 1
G = lambda *p: [f for q in p for f in glob.glob(q, recursive=True) if not f.endswith(".gz")]
take(G("/usr/share/help*/pt*/**/*.page", "/usr/share/help*/pt*/**/*.xml", "/usr/share/help*/pt*/**/*.docbook"), 18, 2400, True); a = len(T)
take([f for f in G("/usr/lib/python3.12/*.py") if not f.endswith(("heapq.py", "argparse.py"))], 14, 2400); take(G("/usr/include/*.h"), 6, 2400); take(G("/usr/share/perl/5*/*.pm", "/usr/share/bash-completion/completions/*"), 6, 2400); take(G("/usr/share/doc/**/README*", "/usr/share/help*/C/**/*.page"), 16, 2600, True)
L = open("cache/long.txt").read(); T += [tk.encode(L[k:k + 2600]).ids for k in range(20000, 38000, 3000)]
for f in ("cache/gen.npz", "cache/gen2.npz"): z = np.load(f); T += [z[k].tolist() for k in z.files if k.endswith("_ids")]
json.dump(T, open("exp/pmu/out/calids.json", "w")); print(a, "Portuguese of", len(T), "texts,", sum(map(len, T)), "tokens")
