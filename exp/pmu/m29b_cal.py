# collects X'X of the inputs of the attention output matrix (o), of the value matrix (v) and of the output layer (u) over calibration text; for gptq.py. args: tokens
import threading; N = int(args[0]) if args else 4096; os.makedirs(D + "/v/cal2", exist_ok=True); g = open("src/gpu.py").read(); c = open("src/gpu.cl").read()
c += "\nSG kernel void grab(global const half *A, global half *B, int n) { int o = get_global_id(1) * n + get_group_id(0) * 128; WH8(B + o, RH8(A + o)); }\n"
def sub(a, b): global g; assert g.count(a) == 1, a; g = g.replace(a, b)
sub('            add("qkv", (Y, SK,', '            add("grab", (X, s.GV.ctypes.data + v * MT * H * 2, i(H)), H // 8, 1, 16, par=0); add("grab", (X + (MT * H * 2 if multi else 0), s.GO.ctypes.data + v * MT * H * 2, i(H)), H // 8, 1, 16)\n            add("qkv", (Y, SK,')
sub('            each("rows8", (AW, AS + 8576 * 4', '            each("rows8", (AW, AS + 8576 * 4')
sub("        U = a_(s.U); s.first", "        s.GV, s.GO = s.buf((48, MT, H), f16), s.buf((48, MT, H), f16); U = a_(s.U); s.first")
open(D + "/v/cal2/gpu.py", "w").write(g); open(D + "/v/cal2/gpu.cl", "w").write(c); e = load("cal2"); from runtime import LAYERS
seqs = [q[:320] for q in json.load(open(D + "/out/calids.json"))]; t0 = pc()
HO = np.zeros((24, 2304, 2304), np.float32); HV = np.zeros((24, 2304, 2304), np.float32); HU = np.zeros((2304, 2304), np.float32); n = 0; pool = __import__("concurrent.futures").futures.ThreadPoolExecutor(10); f32 = np.float32
Z = 256; BO = np.zeros((48, Z, 2304), f32); BV = np.zeros((48, Z, 2304), f32); BU = np.zeros((Z, 2304), f32); m = 0
def keep(v, T): BO[v, m:m + T] = e.GO[v, :T]; BO[v, m:m + T] *= 16; BV[v, m:m + T] = e.GV[v, :T]; BV[v, m:m + T] *= 16
def fold(l):
    for v in range(48):
        if LAYERS[v] == l: HO[l] += BO[v, :m].T @ BO[v, :m]; HV[l] += BV[v, :m].T @ BV[v, :m]
def flush():
    global m, HU
    if m: list(pool.map(fold, range(24))); HU += BU[:m].T @ BU[:m]
    m = 0
for k, q in enumerate(seqs):
    e.reset()
    if k % 10 == 0: print(k, n, f'{pc() - t0:.0f} s')
    for i in range(0, len(q) // 8 * 8, 64):
        t = q[i:i + 64]; t = t[:len(t) // 8 * 8]
        if m + len(t) > Z: flush()
        e.run(t); BU[m:m + len(t)] = np.array(e.XH[:len(t)], f32) * 16; list(pool.map(lambda v: keep(v, len(t)), range(48))); m += len(t); e.commit(len(t)); n += len(t)
flush()
np.save(D + "/out/hess_k.npy", HO); np.save(D + "/out/hess_q.npy", HV); print(f"{n} tokens in {pc() - t0:.0f} s, done")
