import sys, time, torch; sys.path.insert(0, "ref"); import refmodel as R; from text import IDS, T
torch.set_num_threads(4); t = time.time(); m, head, cfg = R.load(); print(f"loaded {time.time()-t:.0f}s, {len(IDS)} tokens, layer types ok={cfg.layer_types.count('hybrid_sliding')}", flush=True)
t = time.time(); lg = R.logits(m, head, IDS); print(f"forward {time.time()-t:.0f}s")
tg = torch.tensor(IDS[1:]); nll = torch.nn.functional.cross_entropy(lg[:-1], tg, reduction="none")
print(f"NLL {nll.mean():.3f} median {nll.median():.3f} top1 {(lg[:-1].argmax(-1)==tg).float().mean():.3f}"); torch.save(lg.half(), "cache/ref_logits.pt")
for c in (len(IDS)//4, len(IDS)//2, len(IDS)-1): print(repr(T.decode(IDS[max(0,c-8):c+1])), "->", [T.decode([i]) for i in lg[c].topk(4).indices.tolist()])
