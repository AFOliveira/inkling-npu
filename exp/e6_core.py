import sys; sys.path[:0] = ["src", "exp"]; sys.argv = ["x"]; import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    src = open("exp/e5_kv.py").read().split('bench("weights i8')[0]; exec(src)
import graphs as Q
for P, f in ((1023, False), (1023, True), (4095, True)): bench(f"attn_core P={P} full={f}", Q.attn_core(1, P, f))
bench("attn_core P=1023 i4 q/g/o", Q.attn_core(1, 1023, False, ov.Type.i4))
bench("experts", Q.experts(1)); 
for o in ("optimization-level=2", "optimization-level=3"): bench("experts " + o, Q.experts(1), {"NPU_COMPILATION_MODE_PARAMS": o}); bench("attn_core " + o, Q.attn_core(1, 1023, False), {"NPU_COMPILATION_MODE_PARAMS": o})
