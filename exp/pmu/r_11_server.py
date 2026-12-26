"""serve.main() of a version (REV) on the engine without weights. The first answer is a long bash call; once it has begun, only the 3 GB for other programs are left (MODE room), or memory is plentiful (MODE plenty)"""
import os; exec(open(os.path.dirname(os.path.abspath(__file__)) + "/r_srv.py").read())
WORDS = " ".join(f"build/old_{i * 37 % 1000}/tmp" for i in range(int(os.environ.get("COUNT", "500")))); CMD = "echo " + WORDS
def ANSWER(ids, k):
    if k == 0 and os.environ.get("MODE", "room") == "room": gpu.available = lambda: gpu.RESERVE
    if k == 0: a = call("bash", command=CMD); print(f"WANTS a command of {len(CMD)} characters, {len(a)} tokens, that ends with {CMD[-30:]!r}; the prompt has {len(ids)} tokens", flush=True); return a
    print(f"ASKED again with {len(ids)} tokens", flush=True); return text("Done.")
serve.main()
