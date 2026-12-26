c = F["gpu.cl"]; a, b = c.index("SG kernel void gate_down("), c.index("// Y [t][step] = X W' for INT4 rows with a scale per 48 columns"); m = c[a:b]
m = m.replace("get_group_id(1) % ni", "get_group_id(1) - third(get_group_id(1), ni) * ni").replace("get_group_id(1) / ni", "third(get_group_id(1), ni)")
F["gpu.cl"] = c[:a] + m + c[b:]
cl("inline float inv(float ss)", "inline int third(int g, int ni) { return ni == 1 ? g : g * 21846 >> 16; }      /* g / ni for ni = 1 or 3: a real division is 1 KB of code */\ninline float inv(float ss)")
