# runs r_3_child.py in processes of their own while the bench stands still: a small OpenCL context without weights. args: folder,.. room:tokens,.. [driver settings: default,off]
import subprocess; t0 = time.time()
for d in args[0].split(","):
    for how in (args[2] if len(args) > 2 else "default").split(","):
        env = {k: v for k, v in os.environ.items() if k not in ("NEOReadDebugKeys", "ReturnRawGpuTimestamps", "ExperimentalEnableDeviceAllocationCache", "OCL_ICD_VENDORS")}
        if how == "off": env.update(NEOReadDebugKeys="1", ExperimentalEnableDeviceAllocationCache="0")
        for c in args[1].split(","): r = subprocess.run([sys.executable, "exp/pmu/r_3_child.py", d, *c.split(":")], env=env, capture_output=True, text=True, timeout=60); print(f"{time.time() - t0:4.0f} s  {'/'.join(d.split('/')[-2:])}, reuse of freed blocks: {how:7}  {r.stdout.strip()}{r.stderr.strip()[-600:]}")
