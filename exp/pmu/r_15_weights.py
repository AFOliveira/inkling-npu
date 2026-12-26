# do saved states notice other weights? REV=folder of the version. 1. the version's own __init__() and load() with a library that computes nothing, on folders with other weight files: which tag do states get?
exec(open("/home/afonso/inkling-npu/exp/pmu/r_s3.py").read()); import io, glob; Real = gpu.GpuEngine; shutil.copy(REV + "/gpu.cl", T + "/src/gpu.cl"); MODEL = P_ + "/models/i4cw"; err = sys.stderr; sys.stderr = io.StringIO()
class Dead:
    """takes every call; memory only exists as numbers, or for the CPU"""
    at = 1 << 40
    def __init__(s): s.m = []
    def __getattr__(s, k): return lambda *a: 0
    def g_msg(s): return b"-"
    def g_alloc(s, n, host):
        if host: s.m.append(np.zeros(min(n, 1 << 27) + 4096, np.uint8)); return s.m[-1].ctypes.data + 4095 & ~4095
        Dead.at += n; return Dead.at
class Probe(Real):
    def fill(s, jobs): s.files_ = sorted({os.path.basename(j[0]) for j in jobs if isinstance(j[0], str)})
    def build(s): s.kv, s.past = [], []
    def finals(s): pass
def folder(name, **files):
    d = f"{T}/{name}"; os.makedirs(d + "/blobs")
    for f in ("experts.bin", "experts.json", "rest.bin", "rest.json", "scales.npz"): os.symlink(f"{MODEL}/{f}", f"{d}/{f}")
    for f, t in files.items(): f = f.replace("_bin", ".bin"); open(f"{d}/{f}", "wb").truncate(os.path.getsize(MODEL + "/int4.bin")); os.utime(f"{d}/{f}", (t, t))
    return d
gpu.library = Dead; tags = []
for name, d in (("plain rounding (int4_plain.bin)", folder("a", int4_plain_bin=1e9)), ("convert_int4.py has been run (int4.bin)", folder("b", int4_plain_bin=1e9, int4_bin=1.1e9)), ("convert_int4.py has been run again (newer int4.bin)", folder("c", int4_bin=1.2e9)), ("nothing changed since", folder("d", int4_bin=1.2e9))): e = Probe(d, 4096, draft=False); tags.append(e.tag); print(f"{VERSION} 1. {name:52} weights from {', '.join(e.files_):28} kernels cached as {os.path.basename(e.blob)}  states marked {e.tag}", flush=True)
# 2. the server with an engine whose keys and values depend on the weights: a state from before, and the same question read from scratch
gpu.GpuEngine = Real; sys.stderr = io.StringIO(); I = sys_(words(7000, 77)); q = I + user("What is new?"); old = Stub.__init__
def init(s, *a, **k): old(s, *a, **k); s.tag = tags[WEIGHTS[0]]
Stub.__init__ = init; app, port = server(); post(port, I + user(words(3000, 5))); print(f"{VERSION} 2. saved with the first weights:", disk(app.model)); WEIGHTS[0] = 1; app.model = None; r = post(port, q); M = app.model; k = r[3]["prompt_tokens_details"]["cached_tokens"]
[os.remove(f) for f in M.files]; app.model = None; s = post(port, q); print(f"{VERSION} 2. started again with the other weights: {k} of {r[3]['prompt_tokens']} tokens taken from the state of the first weights; answer as when read from scratch: {r[1] == s[1]}")
