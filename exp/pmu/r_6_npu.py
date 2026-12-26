# the server on the NPU engine (--npu-only, and the fall-back when there is no usable OpenCL driver): its own mark, reach, rewind, most, fit; only the computing is made up. REV=folder of the version
exec(open("/home/afonso/inkling-npu/exp/pmu/r_s3.py").read())
class Npu(runtime.Engine):
    def __init__(s, path, ctx_len=4096, **k): assert not k, f"R.Engine() does not take {list(k)}"; s.PF, s.n, s.draft = ctx_len - 1, 0, None
    def reset(s): s.n = 0
    def warm(s): pass
    def forward(s, toks, want_logits=True, raw=False): s.n += len(toks); y = np.zeros(NV, np.float16); y[1000 + s.n % 50] = 20; return y
    def check(s, toks): return np.stack([np.eye(1, NV, 1000 + (s.n + i) % 50, dtype=np.float16)[0] * 20 for i in range(len(toks))])
    def commit(s, k): s.n += k
import re, inspect; runtime.Engine_ = runtime.Engine; src = inspect.getsource(runtime.Engine); print(f"{VERSION}: 'marks' in class Engine of runtime.py: {len(re.findall(r'marks', src))} times; in serve.py: {open(T + '/src/serve.py').read().count('e.marks')} times")
class Broken(gpu.GpuEngine):
    def __init__(s, *a, **k): raise OSError("no driver")
real = importlib = None; import importlib.util; sp = importlib.util.spec_from_file_location("gpu_real", T + "/src/gpu.py"); g2 = importlib.util.module_from_spec(sp); sp.loader.exec_module(g2); g2.GpuEngine = Broken; g2.R = types.SimpleNamespace(Engine=Npu); sys.stderr = quiet      # the version's own open_engine()
make[0] = g2.open_engine
for how, k in (("--npu-only", dict(npu_only=True, ctx=8192)), ("no usable driver", dict(npu_only=False, ctx=131072))):
    app, port = server(**k)
    for stream in (True, False):
        try: r = post(port, user("hello"), stream)
        except Exception as x: r = "-", None, repr(x), None
        print(f"  {how:16} {'stream' if stream else 'whole '}  status {r[0]}  text {str(r[1])[:30]!r}  error {r[2]}", flush=True)
