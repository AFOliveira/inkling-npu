# from C_k: GL groups of 8 threads with other tokens and the same blocks in one work group, so on one core: attnf_8g
GL = int(os.environ["GL"])
i = F["gpu.cl"].index("#define ATTNF(N, TH, KEEP, H2)"); j = F["gpu.cl"].index("ATTNF(1, 4, 1, 0)"); m = F["gpu.cl"][i:j]
def r(a, b):
    global m; assert m.count(a) == 1, (a, m.count(a)); m = m.replace(a, b)
r("#define ATTNF(N, TH, KEEP, H2) SG kernel void attnf_##N(", "#define ATTNG(NAME, N, TH, KEEP, H2, GL) SG kernel void NAME(")
r("t = k_ % n_ * N, k = k_ / n_ & 15, g = k_ / n_ >> 4, s = get_sub_group_id()", "s_ = get_sub_group_id(), s = s_ % TH, t = (k_ % n_ * GL + s_ / TH) * N, k = k_ / n_ & 15, g = k_ / n_ >> 4")
r("W##TH o[3 * N];", "S += s_ / TH * 1536; W##TH o[3 * N];")
F["gpu.cl"] = F["gpu.cl"][:j] + m + f"ATTNG(attnf_8g, 8, 8, 0, 0, {GL}) " + F["gpu.cl"][j:]
