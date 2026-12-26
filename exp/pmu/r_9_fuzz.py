# tidy() alone, on files that only exist as numbers: 20,000 random lists. Is the needed file kept, are the limits kept, is as little deleted as possible? REV=folder of the version
exec(open("/home/afonso/inkling-npu/exp/pmu/r_s3.py").read()); r = np.random.default_rng(3); bad = {}; cnt = dict(saved=0, refused=0, need_lost=0, over=0)
os.path.getmtime = lambda f: F[f][1]; gs = os.path.getsize; os.path.getsize = lambda f: F[f][0] if f in F else gs(f); os.remove = lambda f: gone.append(f); os.statvfs = lambda d: types.SimpleNamespace(f_bavail=int(space - sum(v[0] for v in F.values())), f_frsize=1)
for i in range(20000):
    M = serve.Model.__new__(serve.Model); M.np = np; M.dir = "/"; ids = r.integers(0, 5, 60).astype(np.int32); F = {}; M.files = {}; gone = []; space = float(r.uniform(6, 60)) * 1e9
    for k in range(int(r.integers(1, 9))):
        n = int(r.integers(1, 60)); t = ids[:n].copy() if r.random() < .4 else r.integers(0, 5, n).astype(np.int32); f = f"f{k}" + "-start" * (r.random() < .3)
        if sum(v[0] for v in F.values()) + n * 3e7 < min(serve.KEEP_BYTES, space / 8): F[f] = (n * 3e7, float(r.random())); M.files[f] = t
    if not F: continue
    M.need = str(r.choice(list(F))) if r.random() < .8 else None; more = 60 * 3e7 * float(r.uniform(.3, 1.6)); most = min(serve.KEEP_BYTES, space / 8); ok = M.tidy(ids, more); left = sum(F[f][0] for f in M.files); cnt["saved" if ok else "refused"] += 1; cnt["need_lost"] += bool(M.need and M.need not in M.files); cnt["over"] += ok and (left + more > most + 1 or len(M.files) >= serve.KEEP)
    if not ok and gone: bad["deleted although nothing is saved"] = bad.get("deleted although nothing is saved", 0) + 1
print(VERSION, cnt, bad or "nothing else wrong")
