# reading speed: the same text, whole prompt lengths. args: lengths,..
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"; import sys, time; sys.path[:0] = ["src", "exp"]; from gpu import open_engine; from tokenizers import Tokenizer
Ns = list(map(int, sys.argv[1].split(","))); q = Tokenizer.from_file("models/src/tokenizer.json").encode(open("/usr/lib/python3.12/argparse.py").read() + open("cache/long.txt").read() + open("/usr/lib/python3.12/tarfile.py").read()).ids; e = open_engine("models/i4cw", max(Ns) + 512, verbose=False); e.warm()
for N in Ns: e.reset(); t = time.time(); e.prefill(q[:N], raw=True); dt = time.time() - t; print(f"read {N}: {dt:.1f} s, {N/dt:.0f} tok/s", flush=True)
