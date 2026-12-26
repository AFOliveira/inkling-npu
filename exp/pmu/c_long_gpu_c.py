# gpu.c: g_where(command, from, to) and g_at(position): commands that only run at some positions. Works on src/gpu.c and on track D's version.   python3 exp/pmu/c_long_gpu_c.py FILE
import sys; p = sys.argv[1]; s = open(p).read()
def r(a, b):
    global s; assert s.count(a) == 1, (a, s.count(a)); s = s.replace(a, b)
r("int name, alone, per, lo, hi, off; } Cmd;", "int name, alone, per, lo, hi, off, from, to; } Cmd;")
r("c->alone = !with_previous; c->off = 0;", "c->alone = !with_previous; c->off = 0; c->from = 0; c->to = 1 << 30;")
r("static struct { cl_event e; double t0; int k, a, b, T, profile; } sub[4];", "static struct { cl_event e; double t0; int k, a, b, T, profile, at; } sub[4];")
r("// queue commands a..b-1 (gy counts", """// command i only runs at positions from..to-1; g_at: the position of the batches submitted from now on
static int at; void g_where(int i, int from, int to) { cmds[i].from = from; cmds[i].to = to; }
void g_at(int position) { at = position; }
static int runs(const Cmd *c, int T, int p) { return T >= c->lo && T <= c->hi && !c->off && p >= c->from && p < c->to; }
// queue commands a..b-1 (gy counts""")
r("sub[h].profile = profile;\n", "sub[h].profile = profile; sub[h].at = at;\n")
r("if (!(T < cmds[i].lo || T > cmds[i].hi || cmds[i].off)) last = i;", "if (runs(cmds + i, T, at)) last = i;")
r("if (T < c->lo || T > c->hi || c->off) continue;", "if (!runs(c, T, at)) continue;")
r("if (T < cmds[i].lo || T > cmds[i].hi || cmds[i].off) { span[2 * i] = 0; continue; }", "if (!runs(cmds + i, T, sub[h].at)) { span[2 * i] = 0; continue; }")
open(p, "w").write(s)
