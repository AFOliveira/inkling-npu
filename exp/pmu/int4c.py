# engine side of int4b.py. WU: the output layer too
exec(open("exp/pmu/int4b.py").read())
py("class GpuEngine(R.Engine):\n", '''A4, A4Z, WZ = 2144 * 4992, 2144 * 4992 + 576 * 6656, 50015 * 4992
class GpuEngine(R.Engine):
    def prepare(s):
        s.AW = [s.buf((A4Z,), np.uint8, False) for _ in range(24)]; s.WU4 = s.buf((WZ,), np.uint8, False); f = "models/i4cw/attn4b.bin"; s.fill([(f, l * A4Z, A4Z, s.AW[l]) for l in range(24)] + [(f, 24 * A4Z, WZ, s.WU4)])
''')
py("past(s.AW[l], AZ)", "past(s.AW[l], A4Z)")
py('each("rows4", (AW, X, Y, U, i(multi)), 1888 * 16, 1, 16, 8, 1); each("rows8", (AW, AS, X, Y, U, i(H), i(8576), i(multi), i(AV - 7552 * H), i(7552)), 256 * 16, 1, 16, 8, 1);', 'each("rows4", (AW, X, Y, U, i(multi)), 2144 * 16, 1, 16, 8, 1);')
py('each("rows8", (AW, AS + 8576 * 4, O, AY, U, i(3072), i(H), i(0), i(AO), i(0)), H // 4 * 16, 1, 16, 8)', 'each("out4", (AO4, O, AY, U), H // 4 * 16, 1, 16, 8)')
cl("global const uchar *W = W0 + (long)g * 6656;", "global const uchar *W = W0 + 10702848 + (long)g * 6656;"); F["gpu.py"] = F["gpu.py"].replace("(AO4, O, AY, U)", "(AW, O, AY, U)")
if WU: i = F["gpu.py"].index('s.out = s.add("logits"'); j = F["gpu.py"].index("\n", i); F["gpu.py"] = F["gpu.py"][:i] + 's.out = s.L.g_count(); [s.add(f"log4_{n}", (s.view(s.WU4, WZ), a_(s.XH), a_(s.LG), a_(s.UL)), 50015 * 16, 1, 16, 8, 0, a, b) for n, a, b in ((1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 4, 4), (6, 5, 6), (8, 7, 8))]' + F["gpu.py"][j:]; py("s.L.g_submit(s.out, s.out + 1, n, s.prof)", "s.L.g_submit(s.out, s.out + 6, n, s.prof)")
