# long runs: normal steps against steps in which the GPU leaves out F/16 of every expert and CPU threads do that many bytes meanwhile. args: tokens "cpus/F ..." seconds
import ctypes as ct; C = ct.CDLL("exp/pmu/out/libehelp.so"); C.help_start.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_size_t, ct.c_int]; C.help_bytes.restype = ct.c_uint64
T, SEC = int(args[0]), float(args[2]); jobs = args[1].split(); EACH = 96 << 20; q = (ids * 3)[60:60 + T]; ff = lambda f: int(rd(f"/sys/class/drm/card1/gt/gt0/{f}") or 0)
libc = ct.CDLL(None); import mmap; mm = mmap.mmap(-1, 8 * EACH + (2 << 20)); mm.madvise(mmap.MADV_HUGEPAGE); M = np.frombuffer(mm, np.uint8); M[:] = 0x5A; R = {}
for r in jobs:
    cp, F = r.split("/"); e = load("E_share" + F if cp != "none" else "src"); c = {"none": [], "2L": [20, 21], "2E": [12, 13], "4E": [12, 13, 14, 15], "4E2L": [12, 13, 14, 15, 20, 21], "22E": [12, 13, 16, 17], "8E": list(range(12, 20)), "1P": [2]}[cp]; a = np.array(c or [0], np.int32); fill(e, 40); [e.run(q) for _ in range(3)]
    if c: C.help_start(e.FLAG.ctypes.data, a.ctypes.data, len(c), M.ctypes.data, EACH, 1 if T == 1 else 2)
    t0 = pc(); w, f, thr, tm = [], [], [], []; b = None
    while pc() - t0 < SEC:
        t = pc(); e.run(q); d = pc() - t
        if pc() - t0 > SEC * .45:
            if b is None: b = C.help_bytes() if c else 0; n0 = len(w)
            w.append(d); f.append(ff("rps_act_freq_mhz")); thr.append(ff("throttle_reason_pl1")); tm.append(temp())
    got = (C.help_bytes() - b) / max(1, len(w) - 1) / 1e6 if c else 0
    if c: C.help_stop()
    print(f"T={T} {r:8s}: {np.mean(w)*1e3:.2f} ms (median {np.median(w)*1e3:.2f}); GPU {np.mean(f):.0f} MHz, at the power limit {np.mean(thr)*100:.0f}%, {np.mean(tm):.0f} C; CPU did {got:.0f} MB per step", flush=True)
