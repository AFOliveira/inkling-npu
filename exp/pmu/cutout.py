# versions of BASE with a part of attn4 left out. usage: python3 cutout.py BASE
import os, sys, shutil; B = sys.argv[1]; d = f"exp/pmu/v/{B}"; s = open(d + "/gpu.cl").read()
def var(n, reps):
    t = s
    for a, b in reps: assert t.count(a) == 1, (n, a[:60], t.count(a)); t = t.replace(a, b)
    os.makedirs(f"exp/pmu/v/{n}", exist_ok=True); open(f"exp/pmu/v/{n}/gpu.cl", "w").write(t); shutil.copy(d + "/gpu.py", f"exp/pmu/v/{n}/gpu.py")
cut = lambda a, b: (s[s.index(a):s.index(b, s.index(a))], "")
noV = cut("        V2(0, 0, 01) V2(0, 1, 23)", " } barrier(CLK_LOCAL_MEM_FENCE); }"); noK = ("if (d <= last) LOOP for (int c = 0; c < 4; c++) { half2 z4[12]", "LOOP for (int c = 0; c < 0; c++) { half2 z4[12]")
var("X_noV", [noV]); var("X_noK", [noK]); var("X_no", [noV, noK]); var("X_noQ", [("half2 z4[12]; for (int j = 0; j < 12; j++) z4[j] = as_half2(intel_sub_group_block_read_us2((global const ushort *)(Q + ((t + j / 3) * 24 + g * 3 + j % 3) * 128 + c * 32)));", "half2 z4[12]; for (int j = 0; j < 12; j++) z4[j] = (half2)(a[j] + c, a[j] - c);")])
