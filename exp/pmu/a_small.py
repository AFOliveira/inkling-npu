# smaller code for the small kernels, same results. a_small.py NAME PIECE..   -> exp/pmu/v/A_NAME from the pieces in a_parts/
import subprocess, sys
subprocess.run([".venv/bin/python", "exp/pmu/mk.py", "A_" + sys.argv[1]], input="".join(open(f"exp/pmu/a_parts/{p}.py").read() for p in sys.argv[2:]).encode(), check=True)
