# what a kernel's code consists of: instructions per kind. args: asm folder, kernels..
import sys, re, glob, collections
d = sys.argv[1]
for f in sorted(glob.glob(d + "/*_entry_*.asm")):
    t = open(f).read().splitlines(); k = next((re.search(r"\.kernel (\S+)", l).group(1) for l in t if ".kernel" in l), "?")
    if len(sys.argv) > 2 and k not in sys.argv[2:]: continue
    c = collections.Counter(); w = 0; blocks = []; lab = "top"; n = 0
    for l in t:
        m = re.match(r"^(?:\([^)]*\)\s*)?\s*(?:\([^)]*\)\s*)?([a-z][a-z0-9_.]*)\s", l)
        if re.match(r"^L\d+|^\S+:", l): blocks.append((lab, n)); lab = l.split(":")[0]; n = 0; continue
        if not m or l.startswith("//") or l.startswith("."): continue
        c[m.group(1).split(".")[0]] += 1; b = 8 if "Compacted" in l else 16; w += b; n += b
    blocks.append((lab, n)); print(f"{k}: {w/1024:.1f} KB  " + " ".join(f"{a}:{b}" for a, b in c.most_common(14))); print("    blocks: " + " ".join(str(b) for a, b in blocks if b > 200))
