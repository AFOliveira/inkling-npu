# the draft's NPU graph with the engine's real tensors: alone, after pauses, right after a small job, and while the GPU works
import os, sys, time, threading; os.environ["OPENBLAS_NUM_THREADS"] = "1"; sys.path[:0] = ["src", "exp"]; import numpy as np; from gpu import GpuEngine; from tokenizers import Tokenizer
e = GpuEngine("models/i4cw", 1024, verbose=False); q = Tokenizer.from_file("models/src/tokenizer.json").encode(open("cache/long.txt").read()[:3000]).ids; pc = time.perf_counter; D = e.draft; e.prefill(q[:64]); e.check(q[64:72]); e.commit(8); D.guess(q[72], lambda a, v: (int(a[0]), None), lambda c: False)
G, X = D.req[0][0], D.req[D.C][0]; f = lambda: open("/sys/class/accel/accel0/device/npu_current_frequency_mhz").read().strip()
def med(name, before, n=25):
    ts = []
    for i in range(n): before(); t = pc(); G.infer(); ts.append((pc() - t) * 1e3)
    print(f"{name:58s} {np.median(ts):6.2f} ms (fastest {min(ts):.2f}), NPU {f()} MHz", flush=True)
med("back to back", lambda: None)
for p in (.002, .005, .01, .02, .05, .1): med(f"after a pause of {p*1e3:.0f} ms", lambda: time.sleep(p))
med("pause 100 ms, small job, then this", lambda: (time.sleep(.1), X.infer()))
med("pause 100 ms, small job, 7 ms, then this", lambda: (time.sleep(.1), X.infer(), time.sleep(.007)))
med("pause 100 ms, the same job, 7 ms, then this", lambda: (time.sleep(.1), G.infer(), time.sleep(.007)))
def busy(s): t = pc(); [None for _ in iter(lambda: pc() - t < s, False)]
med("CPU busy for 100 ms (no sleep)", lambda: busy(.1))
med("after the GPU's step (check of 8)", lambda: e.check(q[72:80]))
med("after the GPU's step, small job", lambda: (e.check(q[72:80]), D.join(), X.infer()))
med("after the GPU's step, this job twice", lambda: (e.check(q[72:80]), D.join(), G.infer()))
stop = False
def hum(gap):
    while not stop: G2.infer(); time.sleep(gap)
import graphs as GR, openvino as ov
g = GR.G(); g.out("y", ov.opset13.multiply(g.inp("x", (1, 16)), g.inp("k", (1, 16)))); G2 = e.compile(g.model("tiny")).create_infer_request(); G2.infer()
t = pc(); [G2.infer() for _ in range(200)]; print(f"tiny job {(pc() - t) * 5:.3f} ms")
for gap in (0, .001, .004, .008): stop = False; th = threading.Thread(target=hum, args=(gap,)); th.start(); med(f"GPU's step, tiny jobs every {gap*1e3:.0f} ms meanwhile", lambda: e.check(q[72:80]), 15); stop = True; th.join()
os._exit(0)
