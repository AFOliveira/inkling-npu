# facts hidden in long real text: found again? args: lengths,.. [effort]  (several facts per length, at 5, 50 and 90% depth)
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"; import sys, time; sys.path[:0] = ["src", "exp"]; import chat; from gpu import open_engine
E = sys.argv[2] if len(sys.argv) > 2 else 'none'; Ns = list(map(int, sys.argv[1].split(","))); c = chat.Chat(open_engine("models/i4cw", max(Ns) + 1024, verbose=False), temp=0, effort=E); T = open("cache/long.txt").read(); L = "/usr/lib/python3.12/"; P = T + "\n\n" + "\n\n".join(open(L + f).read() for f in ("argparse.py", "tarfile.py", "statistics.py", "subprocess.py")); ids = c.text(P)
facts = [("The locker code of Marta Figueira is 7341.", "What is the locker code of Marta Figueira?", "7341"), ("The meeting with the Oslo team was moved to Thursday at 14:20.", "To when was the meeting with the Oslo team moved?", "14:20"), ("The spare key of the boathouse is under the blue flowerpot.", "Where is the spare key of the boathouse?", "flowerpot")]
for N in Ns:
    parts = [ids[int(a * N):int(b * N)] for a, b in ((0, .05), (.05, .5), (.5, .9), (.9, 1))]; text = c.T.decode(parts[0]) + "".join(f"\n\n{f[0]}\n\n" + c.T.decode(p) for f, p in zip(facts, parts[1:])); ok = []; t = time.time()
    for f in facts:
        c.reset(); p = c.prompt(f"Document:\n{text}\n\nAnswer from the document above, briefly. {f[1]}"); y = [int(c.e.prefill(p, raw=True).argmax())]
        while len(y) < (24 if E == 'none' else 400) and y[-1] != c.t['content_model_end_sampling']: y.append(int(c.e.forward([y[-1]], raw=True).argmax()))
        a = c.T.decode(y).strip()[-160:]; ok.append(f[2] in a); print(f"  {len(p)} tokens, {f[2]}: {'found' if ok[-1] else 'MISSED'}  {a[-110:] if E != 'none' else a[:70]!r}", flush=True)
    print(f"{N}: {sum(ok)} of {len(ok)}, {time.time()-t:.0f} s", flush=True)
