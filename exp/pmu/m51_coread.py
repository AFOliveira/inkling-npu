# can CPU cores read memory while the GPU does? a real step of one token (GPU limited by memory) with 0.. CPU threads reading beside it
import ctypes; C = ctypes.CDLL("exp/pmu/out/libcoread.so"); C.co_bytes.restype = ctypes.c_uint64; C.co_start.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]; e = load("src"); fill(e); EACH = 1 << 26; M = np.ones(8 * EACH, np.uint8); L = base.L
rate = lambda n: ESZB * n
sets = {"none": [], "1 P": [0], "2 P": [0, 2], "4 P": [0, 2, 4, 6], "4 E": [12, 13, 14, 15], "8 E": list(range(12, 20)), "2 LP-E": [20, 21]}
def gpu_read(sec):
    n, t = 0, pc()
    while pc() - t < sec: e.run(ids[60:61]); n += 1
    return (pc() - t) / n * 1e3
for r in range(2):
    for k, c in sets.items():
        a = np.array(c, np.int32); time.sleep(1.5)
        if c: C.co_start(a.ctypes.data, len(c), M.ctypes.data, EACH); time.sleep(.2); b = C.co_bytes(); t = pc(); time.sleep(.6); alone = (C.co_bytes() - b) / (pc() - t) / 1e9; b = C.co_bytes(); t = pc()
        ms = gpu_read(2.5)
        both = (C.co_bytes() - b) / (pc() - t) / 1e9 if c else 0; f = rd("/sys/class/drm/card1/gt_act_freq_mhz")
        if c: C.co_stop()
        print(f"{k:7s} step {ms:.1f} ms = {2.23e3/ms:.1f} GB/s of weights on average; CPU alone {alone if c else 0:.1f}, beside it {both:.1f} GB/s; {f} MHz {temp()}C", flush=True)
