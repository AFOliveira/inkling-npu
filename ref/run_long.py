import sys, time, torch, numpy as np; sys.path.insert(0, "ref"); import refmodel as R; from text import T
ids = T.encode(open("cache/long.txt").read(), add_special_tokens=False).ids[:1400]; POS = [900, 1020, 1023, 1030, 1200, 1398, 1399]
torch.set_num_threads(6); m, head, cfg = R.load(); R.CONV = R.Converted("models/i4cw"); t = time.time()
with torch.no_grad(): h = m(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0]
lg = torch.tanh(h[POS] @ head.T / 30) * 30; tg = torch.tensor(ids[1:]); nll = torch.cat([torch.nn.functional.cross_entropy(torch.tanh(a @ head.T / 30) * 30, b, reduction="none") for a, b in zip(h[:-1].split(200), tg.split(200))])
np.savez("cache/long.npz", ids=ids, pos=POS, logits=lg.numpy(), nll=nll.numpy()); print(f"{time.time()-t:.0f}s NLL {nll.mean():.3f}")
