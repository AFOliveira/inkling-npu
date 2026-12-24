# accuracy of weight changes on 2,000 tokens (English, code, Portuguese, maths), pairwise against the engine as it is. args: "parts/group", u = output layer
import ctypes, json, sys; fq = ctypes.CDLL("exp/pmu/out/libfq.so").fq; fq.restype = ctypes.c_double; fq.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_long, ctypes.c_int, ctypes.c_void_p]; H = 2304; NV = 200058; idx = json.load(open("models/i4cw/rest.json")); raw = np.memmap("models/i4cw/rest.bin", np.int8, "r"); LB = base.L
from tokenizers import Tokenizer; tk = Tokenizer.from_file("models/src/tokenizer.json")
pt = """Na manhã de segunda-feira, a loja abriu mais cedo do que o costume. A Teresa tinha passado o domingo a arrumar os vestidos de linho por tamanhos e queria ver se as clientes davam pela diferença. Às dez horas entrou a primeira: uma senhora de cabelo curto, que procurava um casaco leve para o casamento do sobrinho em Viana do Castelo. «Não quero nada demasiado formal», avisou, «mas também não quero parecer que vou à praia.» A Teresa mostrou-lhe três modelos, um azul-escuro, um cor de areia e outro verde-seco, e explicou que o segundo podia ser usado depois no dia a dia. A senhora experimentou-os todos, hesitou diante do espelho e acabou por levar o verde, porque lhe lembrava a quinta dos avós. Quando saiu, começou a chover. O vento empurrava as folhas contra a montra e, durante quase uma hora, ninguém entrou. A Teresa aproveitou para telefonar ao fornecedor de Guimarães, que ainda não tinha enviado as malhas de outono, e para rever as contas do mês: vendas um pouco acima do ano passado, margem ligeiramente abaixo, e demasiado dinheiro parado em sapatos que já ninguém queria. Decidiu que, no sábado, faria uma pequena promoção, mas só para quem viesse à loja. """
ma = """To prove that the square root of two is irrational, suppose that it equals p/q in lowest terms. Then p^2 = 2q^2, so p^2 is even and therefore p is even; write p = 2k. Substituting gives 4k^2 = 2q^2, hence q^2 = 2k^2 and q is even as well, which contradicts the assumption that p and q have no common factor. A similar argument works for any prime. The derivative of x^3 - 4x + 1 is 3x^2 - 4, which vanishes at x = 2/sqrt(3) and x = -2/sqrt(3); the second derivative 6x is positive at the first point, so that is a local minimum. If a train leaves at 9:40 and travels 210 km at an average of 84 km/h, the trip takes 2.5 hours and it arrives at 12:10. The probability of drawing two aces from a full deck without replacement is 4/52 times 3/51, that is 1/221. """
texts = [open("cache/long.txt").read()[:3200], open("/usr/lib/python3.12/heapq.py").read()[5200:8000], pt, ma]; seq = [tk.encode(x).ids[:560 // 8 * 8 + 1] for x in texts]
ref = load("c1_4"); e = load("fq"); lsm = lambda x: x - np.log(np.exp(x - x.max(-1, keepdims=True)).sum(-1, keepdims=True)) - x.max(-1, keepdims=True); cap = lambda x: np.tanh(x.astype(np.float32) / 30) * 30
if not hasattr(e, "W2"): e.W2 = None
def logits(m):
    for q in seq:
        m.reset()
        for i in range(0, len(q) - 1 & ~7, 8): y = np.array(m.check(q[i:i + 8])); m.commit(8); yield y, q[i + 1:i + 9]
if "refs17" not in globals() and not hasattr(base, "refs17"): base.refs17 = [(y, t) for y, t in logits(ref)]
def upload(parts, gr):
    er = []
    for l in range(24):
        at = 0; o = np.empty(8576 * H + H * 3072, np.int8)
        for n, r in (("q", 3072), ("g", 3072), ("r", 384), ("k", 1024), ("v", 1024), ("o", H)):
            c = 3072 if n == "o" else H; w = raw[idx[f"{l}.W{n}"][0]:][:r * c]; g = gr.get(n)
            if g: w = np.ascontiguousarray(w); er.append(fq(w.ctypes.data, r, c, g, o[at * H:].ctypes.data))
            else: o[at * H:at * H + r * c] = w
            at += r
        e.ok(LB.g_copy(e.AW[l], o.ctypes.data, o.nbytes))
    return er
for cfg in args:
    t0 = pc(); x = load(cfg[2:]) if cfg.startswith("v:") else e; gr = {n: int(p.split("/")[1]) for p in cfg.split(",") if "/" in p for n in p.split("/")[0]}; er = x is e and upload("", gr); wu = None
    if "u" in gr: w = np.ascontiguousarray(raw[idx["Wu"][0]:][:NV * H]); wu = np.empty_like(w); fq(w.ctypes.data, NV, H, gr["u"], wu.ctypes.data); LB.g_copy(base.WU, wu.ctypes.data, wu.nbytes)
    try:
        K, D, T1 = [], [], []
        for (y, t), (a, _) in zip(logits(x), base.refs17):
            q, p = lsm(cap(y)), lsm(cap(a)); K += (np.exp(p) * (p - q)).sum(-1).tolist(); j = np.arange(8); D += (p[j, t] - q[j, t]).tolist(); T1 += (p.argmax(-1) == q.argmax(-1)).tolist()
    finally:
        if wu is not None: LB.g_copy(base.WU, w.ctypes.data, w.nbytes)
    n = len(K); D = np.array(D); print(f"{cfg:22s} {n} tokens: KL to INT8 mean {np.mean(K):.5f} median {np.median(K):.5f} 99% {np.quantile(K, .99):.3f}; loss change {D.mean():+.4f} ±{D.std()/n**.5:.4f}; same top {np.mean(T1)*100:.1f}%  ({pc()-t0:.0f} s)")
