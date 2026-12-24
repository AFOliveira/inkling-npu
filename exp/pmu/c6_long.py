# at a long context: the same 24 tokens in batches of 1, 3, 5, 8 and 24 must give the same logits to the bit (the bench itself only sees short contexts)
import sys, numpy as np
def main(lab_engine, names):
    from tokenizers import Tokenizer
    ids = Tokenizer.from_file("models/src/tokenizer.json").encode(open("cache/long.txt").read()[:14000]).ids
    for v in names:
        e = lab_engine(v); e.reset(); p = 1500; e.prefill(ids[:p]); e.mark(); ref = None; res = []
        for T in (1, 3, 5, 8, 24):
            e.rewind(p); y = []
            for i in range(0, 24, T): t = ids[p + i:p + min(24, i + T)]; e.run(t); y.append(np.concatenate([(e.head(k, min(8, len(t) - k)), e.LG[:min(8, len(t) - k)].copy())[1] for k in range(0, len(t), 8)])); e.commit(len(t))
            y = np.concatenate(y); ref = y if ref is None else ref; res.append(f"{T}: {'same' if np.array_equal(y, ref) else 'DIFFERENT ' + format(np.abs(y.astype(np.float32) - ref).max(), '.3f')}")
        print(v, " ".join(res), flush=True)
