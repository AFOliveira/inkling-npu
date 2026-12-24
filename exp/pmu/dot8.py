# products summed by a chain of fused multiply-adds in fp16 instead of a tree: fewer instructions. WHERE: which kernels
c = F["gpu.cl"]; i = c.index("inline half dot8("); j = c.index("\n", i) + 1; d = c[i:j]; F["gpu.cl"] = c[:i] + c[j:]; cl("// sums over a work group of 18 sub-groups", d + "// sums over a work group of 18 sub-groups")
if "8" in WHERE: cl("#define MAD8(w, x, a) (a + convert_float(hsum8(w * x)))", "#define MAD8(w, x, a) (a + convert_float(dot8(w, x)))")
if "4" in WHERE: cl("a[r][o + j] += convert_float(hsum8(w[r] * x[j])) * z[r];", "a[r][o + j] += convert_float(dot8(w[r], x[j])) * z[r];")
if "a" in WHERE: cl("a[j] += convert_float(hsum8(k * (half8)(", "a[j] += convert_float(dot8(k, (half8)(")
