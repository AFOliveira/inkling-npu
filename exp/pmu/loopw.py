# kernels per batch size: TR/TO/TL threads that take several pieces each
cl("{ int g = get_group_id(0), t = 0; IN4 ROWS4(N, CV) }", "{ LOOP for (int g = get_group_id(0), t = 0; g < 2144; g += get_num_groups(0)) { IN4 ROWS4(N, CV) } }")
cl("{ int g = get_group_id(0), t = 0; OUT4 ROWS4(N, CV) }", "{ LOOP for (int g = get_group_id(0), t = 0; g < 576; g += get_num_groups(0)) { OUT4 ROWS4(N, CV) } }")
cl("{ int g = get_group_id(0), t = 0; LOG4 ROWS4(N, CV) }", "{ LOOP for (int g = get_group_id(0), t = 0; g < 50015; g += get_num_groups(0)) { LOG4 ROWS4(N, CV) } }")
py("def each(name, *a, most=MT):", "def each(name, args, gx, *a, most=MT, few=None):")
py('add(f"{name}_{n}", *a, lo=lo, hi=hi)', 'add(f"{name}_{n}", args, few or gx, *a, lo=lo, hi=hi)'); py("if most > 8: add(name, *a, lo=9)", "if most > 8: add(name, args, gx, *a, lo=9)")
py("2144 * 16, 1, 16, 8, 1); two(", "2144 * 16, 1, 16, 8, 1, few=TR * 16); two(".replace("TR", str(TR))); py("H // 4 * 16, 1, 16, 8)", f"H // 4 * 16, 1, 16, 8, few={TO} * 16)"); py("WZ // 4992 * 16, 1, 16, 8, most=8)", f"WZ // 4992 * 16, 1, 16, 8, most=8, few={TL} * 16)")
