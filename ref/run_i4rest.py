import sys, time, torch; sys.path.insert(0, "ref"); import refmodel as R; from text import IDS
torch.set_num_threads(4); m, head, cfg = R.load(); ref = torch.load("cache/ref_logits.pt").float(); tg = torch.tensor(IDS[1:]); R.CONV = R.Converted("models/i4cw")
def rep(n, lg): lp, lr = lg.log_softmax(-1), ref.log_softmax(-1); print(f"{n:34} NLL {torch.nn.functional.cross_entropy(lg[:-1], tg):.3f} KL {(lr.exp()*(lr-lp)).sum(-1).mean():.4f} top1 {(lg.argmax(-1)==ref.argmax(-1)).float().mean():.3f}", flush=True)
f = lambda W, g=0: torch.cat([R.fit(w, g) for w in W.split(8192)])
def run(): 
    with torch.no_grad(): return m(input_ids=torch.tensor([IDS]), use_cache=False).last_hidden_state[0]
L = lambda h, W: torch.tanh(h @ W.T / 30) * 30
h = run(); rep("experts i4 (baseline)", L(h, head)); h4 = f(head); rep("+ head i4", L(h, h4))
for l in m.layers:
    for p in (l.self_attn.q_proj.linear, l.self_attn.o_proj.gate_proj, l.self_attn.o_proj.linear): p.weight.data = f(p.weight.data)
h = run(); rep("+ attention q/gate/out i4", L(h, head)); rep("+ both", L(h, h4))
