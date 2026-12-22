"""The official implementation with the original weights on the prompt where our engines miss the fact."""
import sys, time, torch, numpy as np; sys.path.insert(0, "ref"); import refmodel as R; from text import T
z = np.load("cache/recall_prompt.npz"); p, y = z["p"].tolist(), z["y"].tolist(); torch.set_num_threads(6); t = time.time(); m, head, cfg = R.load()
with torch.no_grad(): h = m(input_ids=torch.tensor([p + y]), use_cache=False).last_hidden_state[0]; g = (h[len(p) - 1:-1] @ head.T).argmax(-1).tolist()
print(f"official, original weights: same choice as ours at {sum(a == b for a, b in zip(g, y))} of {len(y)} answer tokens; its choices: {T.decode(g)!r}  ({time.time()-t:.0f}s)")
def top(ids, k=4):
    with torch.no_grad(): v = m(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0, -1] @ head.T
    q = torch.softmax(torch.tanh(v / 30) * 30, -1).topk(k); return [(T.decode([i]), round(x, 3)) for i, x in zip(q.indices.tolist(), q.values.tolist())]
print("official after 'The':", top(p + y[:1])); s = p + y[:1]
for _ in range(5): s.append(T.encode(top(s, 1)[0][0], add_special_tokens=False).ids[0])
print("official, own greedy choice:", repr(T.decode(s[len(p):])))
