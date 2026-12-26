# compiles versions ahead under the names lab.py uses, without weights and without the queue: nice -n 19 taskset -c 20,21 .venv/bin/python exp/pmu/p3_far_comp.py VERSIONS..
import hashlib, importlib.util, os, sys, time; D = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(D)); os.chdir(ROOT); sys.path.insert(0, ROOT + "/src"); import gpu; L = gpu.library(); first = 1
rd = lambda f: open(f).read().strip() if os.path.exists(f) else ""
for v in sys.argv[1:]:
    d = ROOT + "/src" if v == "src" else f"{D}/v/{v}"; pick = lambda f: d + "/" + f if os.path.exists(d + "/" + f) else ROOT + "/src/" + f; src, py = open(pick("gpu.cl")).read(), pick("gpu.py"); key = hashlib.sha1((src + open(py).read() + rd(d + "/opts")).encode()).hexdigest()[:12]
    sp = importlib.util.spec_from_file_location("gpu_" + key, py); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); o = f"-cl-std=CL3.0 -cl-mad-enable -cl-no-signed-zeros -DMT={m.MT} -DRR={m.RR} -DFLOOR=8192 -DNVR=200060 {rd(d + '/opts')}"
    more = getattr(m, "PROGRAMS", {})                                            # further programs of a version: suffix -> options
    for opt, f in ((o, f"{D}/out/k_{key}.bin"), (o + " -DBIG -cl-intel-256-GRF-per-thread", f"{D}/out/k_{key}b.bin"), *((o + " " + x, f"{D}/out/k_{key}{k}.bin") for k, x in more.items())):
        if os.path.exists(f): print(v, "is there:", f); continue
        t = time.time(); r = (L.g_init if first else L.g_program)(src.encode(), opt.encode(), f.encode()); first = 0; print(v, "big" if "BIG" in opt else "main", f"{time.time() - t:.0f} s", "ok" if r >= 0 else L.g_msg().decode()[:3000], flush=True)
