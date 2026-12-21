import sys, time, torch; sys.path.insert(0, "ref"); import refmodel as R; from text import IDS
torch.set_num_threads(4); m, head, cfg = R.load(); ref = torch.load("cache/ref_logits.pt").float(); tg = torch.tensor(IDS[1:])
for v in sys.argv[1:]:
    R.CONV = None if v == "exact" else R.Converted("models/" + v); t = time.time(); lg = R.logits(m, head, IDS); lp, lr = lg.log_softmax(-1), ref.log_softmax(-1)
    kl = (lr.exp() * (lr - lp)).sum(-1); nll = torch.nn.functional.cross_entropy(lg[:-1], tg, reduction="none")
    if v == "exact": torch.save(lg, "cache/ref_logits.pt"); ref = lg
    print(f"{v:14} {time.time()-t:4.0f}s  NLL {nll.mean():.3f}  KL mean {kl.mean():.4f} median {kl.median():.4f}  top1 agree {(lg.argmax(-1)==ref.argmax(-1)).float().mean():.3f}", flush=True)
