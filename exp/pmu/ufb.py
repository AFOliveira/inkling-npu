g = F["gpu.py"]; i = g.index("HV = vw(HB"); g = g[:i] + "FB, AS, SC = vw(FB, 54400 * 4), vw(AS, (8576 + H) * 4), vw(s.ES[l], 128 * 4 * H); " + g[i:]
import re
g = g.replace("rows(AV, AS + 8576 * 4, O,", "rows(AV, AS, O,").replace("s.ES[l], XE, ZE, P)", "SC, XE, ZE, P)").replace("s.ES[l], ZE, YE, P)", "SC, ZE, YE, P)"); F["gpu.py"] = g
cl("global const float *s0 = sc0 + row;", "global const float *s0 = sc0 + skip / H + row;")
