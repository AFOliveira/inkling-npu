"""register bank conflicts of the 3-source instructions, per basic block: python exp/pmu/p1_bc.py VERSION KERNEL [least instructions]. Every conflict costs a cycle"""
import sys, re, glob
for f in glob.glob((sys.argv[1] if "/" in sys.argv[1] else f"exp/pmu/out/asm_{sys.argv[1]}") + "/*_entry_*.asm"):
    t = open(f).read()
    if not re.search(r"\.kernel " + sys.argv[2] + r"\b", t): continue
    lab, D = "top", {}
    for x in t.splitlines():
        m = re.match(r"^(\w+):", x)
        if m: lab = m[1]; continue
        if "dp4a" in x: d = D.setdefault(lab, [0, 0]); d[0] += 1; m = re.search(r"\{BC=(\d+)\}", x); d[1] += int(m[1]) if m else 0
    for lab, (n, c) in D.items():
        if n >= (int(sys.argv[3]) if len(sys.argv) > 3 else 1): print(f"{sys.argv[1]} {sys.argv[2]} {lab}: {n} dp4a = {2 * n} cycles, conflicts {c} ({c / n / 2 * 100:.0f}% more)")
