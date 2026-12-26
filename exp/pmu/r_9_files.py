# is the saved state that a request is about to load still there when it is loaded? REV=folder of the version. Real limits of the version (files, bytes, an eighth of the free space), real sizes in the books
exec(open("/home/afonso/inkling-npu/exp/pmu/r_s3.py").read()); sys.stderr = quiet
def full(p): b = (p + 15) // 16; return 1916928 + 33792 * (8 * b + 40 * (b - max(0, p - 1023) // 16)) + 12579848          # what save() writes with the real engine; the file has 8 + 4 p more
real = os.path.getsize; num = lambda f: int(os.path.basename(f).split("-")[1]); os.path.getsize = lambda f: 8 + 4 * num(f) + full(num(f)) if "/sessions/" in str(f) else real(f); Stub.size = lambda s, p: full(p)
SPACE = 45.4e9; M = None; os.statvfs = lambda d: types.SimpleNamespace(f_bavail=int(SPACE - sum(os.path.getsize(f) for f in (M.files if M else {}))), f_frsize=1)      # 44.7 GB free and 0.75 GB of own files
known = lambda r: f"{r[3]['prompt_tokens_details']['cached_tokens']:6} of {r[3]['prompt_tokens']} tokens known"; tick = lambda: time.sleep(.02)
def show(M): return ", ".join(f"{n}{' (instructions)' if i else ''}" for n, i in disk(M)) + f"; {sum(map(os.path.getsize, M.files)) / 1e9:.2f} GB"
print(f"== {VERSION}: at most {serve.KEEP} files, {serve.KEEP_BYTES / 1e9:.2f} GB, an eighth of the space: {SPACE / 8e9:.2f} GB")
I = sys_(words(7000, 77)); title = user("Write a title of four words for this: " + words(20, 5))
print("1. going back within a conversation, after other conversations have filled the list")
app, port = server()
for k in range(serve.KEEP): post(port, I + user(words(3000, 100 + k))); tick(); post(port, title); tick()
M = app.model; print("   before:", show(M)); A = I + user(words(26000, 500)); r = post(port, A); tick(); post(port, title); tick(); print("   after the first message:", show(M)); a = bot(r[1])
r = post(port, A + a + user(words(26000, 600))); tick(); print("   the conversation goes on:", known(r), "| in memory", M.e.n); n0 = M.e.runs; r = post(port, A + a + user("No. Another way, please.")); print(f"   back to the first message: {known(r)}, {M.e.runs - n0 - 8} read again, {(M.e.runs - n0) / 225:.0f} s at 225 tokens/s | on disk {show(M)}")
print("2. conversations of 100,000 tokens in turn, then back to the first"); app.model = None; [os.remove(f) for f in list(M.files)]; M = None; app, port = server(); C = [I + user(words(93000, 700 + k)) for k in range(4)]; R = []
for c in C: R.append(post(port, c)); M = app.model; tick()
print("   on disk:", show(M), "| in memory the 4th")
for k in range(4): n0 = M.e.runs; r = post(port, C[k] + bot(R[k][1]) + user("Go on.")); tick(); print(f"   conversation {k + 1}: {known(r)}, {(M.e.runs - n0) / 225:4.0f} s of reading | on disk {show(M)}", flush=True)
