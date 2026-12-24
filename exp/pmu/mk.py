"""mk.py NAME [FROM] < edits: makes exp/pmu/v/NAME from FROM (default src) with python edits that call cl(old, new) and py(old, new); opts('...') sets compiler options"""
import sys, os; D = "exp/pmu/v/"; name = sys.argv[1]; fr = sys.argv[2] if len(sys.argv) > 2 else None; os.makedirs(D + name, exist_ok=True)
rd = lambda f: open((D + fr + "/" + f) if fr and os.path.exists(D + fr + "/" + f) else "src/" + f).read()
F = {"gpu.cl": rd("gpu.cl"), "gpu.py": rd("gpu.py")}; O = open(D + fr + "/opts").read() if fr and os.path.exists(D + fr + "/opts") else ""
def sub(f, a, b, n=1): assert F[f].count(a) == n, (f, a[:80], F[f].count(a)); F[f] = F[f].replace(a, b)
def cl(a, b, n=1): sub("gpu.cl", a, b, n)
def py(a, b, n=1): sub("gpu.py", a, b, n)
def opts(x): global O; O += " " + x
exec(sys.stdin.read())
for f in F: open(D + name + "/" + f, "w").write(F[f])
open(D + name + "/opts", "w").write(O) if O else None
