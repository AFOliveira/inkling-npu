# are frames of the desktop late with longer submissions? 2560x1600 at 60 per second drawn by exp/g14_frames.c while the model works. args: tokens,.. "src;1,8,40,240" seconds [shader steps] [version]
import ctypes, subprocess; F = ctypes.CDLL("exp/pmu/out/liba_flush2.so"); sec = float(args[2]); k = args[3] if len(args) > 3 else "8"; e = load(args[4] if len(args) > 4 else "src")
def run(what): return subprocess.run(["exp/pmu/out/a_frames", str(sec), k], capture_output=True, text=True).stdout.strip().split("frames, ")[-1]
import threading; print("nothing else running:", run(0), flush=True)
try:
    assert F.fl_on2() == 0; e.reset(); e.prefill((ids * 40)[:1500])
    for T in map(int, args[0].split(",")):
        q = (ids * 41)[1500:1500 + T]
        for rep in range(2):
            for s in args[1].split(";"):
                pts = np.array([1, 8] + list(range(24, 768, 48)) if s == "src" else [int(x) for x in s.split(",")], np.int32)[:16]; r = []; th = threading.Thread(target=lambda: r.append(run(1))); th.start(); W = []
                while th.is_alive(): F.fl_points(pts.ctypes.data_as(ctypes.c_void_p), len(pts)); t = pc(); h = e.start(q); F.fl_send(); e.finish(h, T); W.append(pc() - t)
                print(f"T={T} points {s}: {r[0]}; step {np.median(W)*1e3:.1f} ms", flush=True)
finally: print("restored" if F.fl_off() == 0 else "NOT RESTORED")
