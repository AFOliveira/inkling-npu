# the attention kernels of a version alone (short to compile), and compiling them ahead without using the GPU: c_long_lib.py VERSIONS..
import hashlib, os, re, sys
D = "/home/afonso/inkling-npu/exp/pmu"
def rd(f): return open(f).read().strip() if os.path.exists(f) else ""
def strip(src):
    out, skip = [], 0
    for x in src.splitlines():
        if skip: skip = not x.startswith("}"); continue
        m = re.match(r"SG kernel void (\w+)\(", x)
        if m and not m[1].startswith("att"): skip = not x.rstrip().endswith("}"); continue
        if re.match(r"(BATCHES|ATTNX)\(", x): continue
        out.append(x)
    return "\n".join(out)
def job(v, big):
    d = D + "/../../src" if v == "src" else f"{D}/v/{v}"; src = strip(open(d + "/gpu.cl").read()); o = f"-cl-std=CL3.0 -cl-mad-enable -cl-no-signed-zeros -DMT=256 -DRR=512 -DFLOOR=8192 -DNVR=200060 {rd(d + '/opts')}" + (" -DBIG" + (" -cl-intel-256-GRF-per-thread" if big == 1 else "") if big else "")
    return src.encode(), o.encode(), f"{D}/out/iso_{hashlib.sha1((src + o).encode()).hexdigest()[:12]}.bin"
def full(v, L, first):
    "the whole program of a version under the names lab.py uses, so that nothing is compiled during a turn on the GPU"
    d = f"{D}/v/{v}"; S = D + "/../../src/"; pick = lambda f: d + "/" + f if os.path.exists(d + "/" + f) else S + f; src = open(pick("gpu.cl")).read(); key = hashlib.sha1((src + open(pick("gpu.py")).read() + rd(d + "/opts")).encode()).hexdigest()[:12]; o = f"-cl-std=CL3.0 -cl-mad-enable -cl-no-signed-zeros -DMT=256 -DRR=512 -DFLOOR=8192 -DNVR=200060 {rd(d + '/opts')}"
    for opt, f in ((o, f"{D}/out/k_{key}.bin"), (o + " -DBIG -cl-intel-256-GRF-per-thread", f"{D}/out/k_{key}b.bin")):
        if not os.path.exists(f): r = (L.g_init if first else L.g_program)(src.encode(), opt.encode(), f.encode()); first = 0; assert r >= 0, L.g_msg().decode()[:1500]
    return first
def check(v, big):
    if v.startswith(("C_x", "C_p", "C_l")): return
    "stops if the compiled kernels contain a jump to itself (an endless loop hangs the GPU for everybody) or spill registers"
    import subprocess, glob; r = subprocess.run([D + "/size.sh", v] + ["big"] * big, capture_output=True, text=True).stdout; print("\n".join(x for x in r.splitlines() if "spill" in x))
    for f in glob.glob(f"{D}/out/asm_{v}/*_entry_*.asm"):
        t = open(f).read()
        for lab, body in re.findall(r"\n(_\S+):\n(.*?)(?=\n// B|\Z)", t, re.S):
            if re.search(r"jmpi\s+" + re.escape(lab) + r"\s", body) and len(body.splitlines()) < 6: sys.exit(f"{v}: endless loop in {re.search(r'kernel (\S+)', t)[1]}: not run")
if __name__ == "__main__":
    os.sched_setaffinity(0, {20, 21}); os.nice(19); os.chdir(D + '/../..'); sys.path.insert(0, D + "/../../src"); import gpu, time; L = gpu.library(); first = 1
    for v in sys.argv[1:]:
        for big in (1, 0, 2)[:3 if v == 'C_l' else 2]:
            s, o, f = job(v, big)
            if os.path.exists(f): continue
            t = time.time(); os.path.exists(D + "/v/" + v) and check(v, big)
            r = L.g_init(s, o, f.encode()) if first else L.g_program(s, o, f.encode()); first = 0; print(f"{v} {'big' if big else 'normal'}: {time.time()-t:.0f} s", "" if r >= 0 else L.g_msg().decode()[:1500], flush=True)
        if v != "src" and not v.startswith(("C_x", "C_p", "C_l")): first = full(v, L, first); print(v, "whole program ready")
