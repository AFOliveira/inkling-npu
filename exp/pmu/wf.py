# the first KB1 / KB2 KB of the attention matrices are read into the GPU cache while small kernels run, and used from there
cl("SG kernel void start(", "SG kernel void load(global const uchar *W, int off, int to, global int *no) { uint z = 0; for (int i = off + get_group_id(0) * 4096; i < to; i += get_num_groups(0) * 4096) z ^= ahead(W + i, 4); if (z == 0x12345678) no[399] = 1; }\nSG kernel void start(")
cl("int row = get_group_id(0) * 4, T = U[0];", "int row = get_global_id(0) / 16 * 4, T = U[0];")
g = F["gpu.py"]
# rows in two parts: cached start, uncached rest
g = g.replace("rows = lambda *args, R, par=0: add(\"rows8\", args, R // 4 * 16, 1, 16, 8, par)", "rows = lambda *args, R, par=0, hd=0: (hd and add('rows8', (AW, *args[1:]), hd // 4 * 16, 1, 16, 8, par), add('rows8t', (*args, i(hd)), (R - hd) // 4 * 16, 1, 16, 8, 1 if hd else par))")
g = g.replace("i(multi), i(0), R=8576, par=1)", f"i(multi), i(0), R=8576, par=1, hd={R1})").replace("i(0), i(8576 * H), R=H)", f"i(0), i(8576 * H), R=H, hd={R2})")
if R2: a = 'add("attn", ('; g = g.replace(a, f"add('load', (AW, i(8576 * H), i(8576 * H + {R2} * 1152), P), {N} * 16, 1, 16, par=1); add(\"attn\", ("); b = "loc(16 * 400)), 256, 8, 256)"; assert g.count(b) == 1; g = g.replace(b, f"loc(16 * 400)), 256, 8, 256); add('load', (AW, i(8576 * H + {R2} * 1152), i(8576 * H + {R2} * 3072), P), {N} * 16, 1, 16, par=1)")
F["gpu.py"] = g
c = F["gpu.cl"]; i = c.index("#define ROWS8K("); j = c.index("ROWS8K(rows8, float, )"); body = c[i:j]; t = body.replace("ROWS8K(name", "ROWS8T(name").replace("int multi, int skip)", "int multi, int skip, int from)").replace("int row = get_global_id(0) / 16 * 4,", "int row = from + get_group_id(0) * 4,")
F["gpu.cl"] = c[:j] + t + "ROWS8T(rows8t, float, )\n" + c[j:]
