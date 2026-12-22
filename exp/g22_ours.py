import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, numpy as np; sys.path.insert(0, "src"); import chat; from gpu import open_engine
gpu = sys.argv[1] == "gpu"; c = chat.Chat(open_engine("models/i4cw", 4096, gpu=gpu, verbose=False), temp=0); z = np.load("cache/recall_prompt.npz"); v = c.e.prefill(z["p"].tolist() + z["y"].tolist()[:1], raw=True).astype(np.float64); v = np.tanh(v / 30) * 30; q = np.exp(v - v.max()); q /= q.sum(); print("ours on", sys.argv[1], "after 'The':", [(c.T.decode([int(i)]), round(float(q[i]), 3)) for i in np.argsort(-q)[:4]])
