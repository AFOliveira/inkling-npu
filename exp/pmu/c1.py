exec(open("exp/pmu/pfr.py").read()); NEXT = 1; exec(open("exp/pmu/pfr2.py").read())
g = F["gpu.py"]
# small matrices: past the cache for few tokens, through it when many tokens share them
g = g.replace('HV = vw(HB, (1240 * H + 16384) * 2); ', 'HV = vw(HB, (1240 * H + 16384) * 2); two = lambda name, args, *shape, par=0: [add(name, [M if a is HB else a for a in args], *shape, 1, par, lo, hi) for M, lo, hi in ((HV, 1, HT), (HB, HT + 1, MT))][0]; ')
import re
for n in ("gate_down", "gate_up", "rows16", "router"):
    m = [x for x in re.finditer(re.escape(f'add("{n}", (H') + r'V, ', g)]; assert len(m) == 1, (n, len(m)); a = m[0].start(); g = g[:a] + g[a:].replace("add(", "two(", 1).replace("(HV,", "(HB,", 1)
g = g.replace('16, 1, 16, par=1)\n            add("qkv", (Y, SK, FB, HV,', '16, 1, 16, par=1)\n            two("qkv", (Y, SK, FB, HB,'); F["gpu.py"] = g
g = F["gpu.py"]; a = "import"; g = g.replace("        AZ, vw = ", f"        HT = {HTV}\n        AZ, vw = ", 1); F["gpu.py"] = g
