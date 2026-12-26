# variants of C_f that leave one part out (wrong results, only for timing): S same block every time (memory out), K no key products, V no value products, B no barriers, N no scores
mk() { mkdir -p exp/pmu/v/C_x$1; cp exp/pmu/v/C_best/* exp/pmu/v/C_x$1/; python3 - $1 <<'P'
import sys; k=sys.argv[1]; p=f"exp/pmu/v/C_x{k}/gpu.cl"; s=open(p).read(); a=s.index("#define ATTNF("); b=s.index("ATTNF(1,",a); m=s[a:b]; old=m
def r(x,y,n=1):
    global m; assert m.count(x)>=1,(x,m.count(x)); m=m.replace(x,y)
if "S" in k: r("ph = d % (cap / 16) * KVB","ph = (d & 7) * KVB"); r("(b + m * 16) % (cap / 16) * KVB","((b + m * 16) & 7) * KVB")
if "K" in k: r("K8N(N, kk[H2 ? 0 : h * 2], 0) K8N(N, kk[H2 ? 1 : h * 2 + 1], 8)","ALL(j, 3 * N) c[j] += z[j] + kk[H2 ? 0 : h * 2].s0 + kk[H2 ? 1 : h * 2 + 1].s7;")
if "V" in k: r("ADD##TH(u) ALL(j, 3) o[u * 3 + j] +=","int x[3]; ALL(j, 3) x[j] = v[m].s0 + v[m].s3 + w[j]; ALL(j, 3) o[u * 3 + j] +="); r("CV##TH(x[j])", "convert_float(x[j])")
if "C" in k: r("SCORES(N, TH) }","SCOREX(N, TH) }"); s=s.replace("#define WQ(N)","""#define SCOREX(N, TH) { int z = 0; ALL(j, 3 * N) z += c[j]; intel_sub_group_block_write((local uint *)S + s * WQ(N), as_uint(z)); intel_sub_group_block_write((local uint *)SF + s * 2 * FQ(N), as_uint(ks * vs)); }
#define WQ(N)""",1)
if "B" in k: r("barrier(CLK_LOCAL_MEM_FENCE);","")
open(p,"w").write(s.replace(old,m))
P
}
for v in S SK SV SC SB; do mk $v; done
