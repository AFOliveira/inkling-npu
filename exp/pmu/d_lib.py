# for scripts run in the bench, whose library is older than g_setarg: the same two OpenCL calls on the library's own list of commands, and versions that can free caches
import ctypes, subprocess, sys as sys_, io; R_ = sys_.modules["runtime"]
if not hasattr(R_, "NoRoom"): R_.NoRoom = type("NoRoom", (RuntimeError,), {}); R_.Engine.fit = lambda s, n: None; R_.Engine.most = lambda s: s.PF + 1
def setarg_shim():
    if "g_setarg" in base.L.__dict__: return
    lib_ = base.L.L; path = lib_._name; at = {l.split()[2]: int(l.split()[0], 16) for l in subprocess.run(["nm", path], capture_output=True, text=True).stdout.splitlines() if len(l.split()) == 3}; m0 = next(int(l.split("-")[0], 16) for l in open("/proc/self/maps") if "src/libgpu.so" in l)
    ptr_ = lambda n: ctypes.c_uint64.from_address(m0 + at[n]).value; sp = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p)(ptr_("setptr")); cl = ctypes.CDLL("libOpenCL.so.1"); cl.clSetKernelArg.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p]
    def g(c, i, kind, v):
        k = ctypes.c_uint64.from_address(ptr_("cmds") + 56 * c).value
        if kind == ord("p"): r = sp(k, i, v)
        else: x = ctypes.c_int(int(v)); r = cl.clSetKernelArg(k, i, 4, ctypes.byref(x))
        assert r == 0, (c, i, chr(kind), r); return 0
    class F: argtypes = None; __call__ = staticmethod(g)
    base.L.__dict__["g_setarg"] = F()
def grown(name, limit):
    """version `name` with this context limit"""
    setarg_shim(); keep = base.PF; base.PF = limit - 1
    try: e = load(name)
    finally: base.PF = keep
    e.PF = limit - 1; e.free = lambda p: (e.mine.remove(p), base.L.g_free(p)); return e
