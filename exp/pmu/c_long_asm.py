# instructions of a kernel's assembly by kind and basic block, cycles as operations / 8 lanes. args: VERSION KERNEL
import sys, re, glob, collections
for f in glob.glob(f"exp/pmu/out/asm_{sys.argv[1]}/*_entry_*.asm"):
    t = open(f).read()
    if not re.search(r"\.kernel " + sys.argv[2] + r"\b", t): continue
    lab, C = "top", collections.OrderedDict()
    for x in t.splitlines():
        m = re.match(r"^(\w+):", x)
        if m: lab = m[1]; continue
        m = re.match(r"^\s*(?:\([^)]*\))?\s*([a-z][\w.]*)\s*(?:\(\w+\))?\s*\((\d+)\|", x)
        if m: n = m[1]; w = max(1, int(m[2]) / 8); d = C.setdefault(lab, collections.Counter()); d[n.split(".")[0] if not n.startswith(("load", "store")) else n[:9]] += w
    for lab, d in C.items():
        if sum(d.values()) > (int(sys.argv[3]) if len(sys.argv) > 3 else 60): print(lab, f"{sum(d.values()):.0f} cycles:", "  ".join(f"{k} {v:.0f}" for k, v in d.most_common(12)))
