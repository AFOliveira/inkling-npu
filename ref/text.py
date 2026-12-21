from tokenizers import Tokenizer
T = Tokenizer.from_file(__file__.rsplit("/", 2)[0] + "/models/src/tokenizer.json")
DOC = """The European Union's largest member state by area is France, while Germany has the largest population. The Danube, which rises in the Black Forest, flows through ten countries before reaching the Black Sea.
def moving_average(values, window):
    if window <= 0:
        raise ValueError("window must be positive")
    total, out = 0.0, []
    for i, v in enumerate(values):
        total += v
        if i >= window:
            total -= values[i - window]
        if i >= window - 1:
            out.append(total / window)
    return out
A loja abriu às nove da manhã e, antes do meio-dia, já tinha vendido metade dos casacos da nova coleção. A dona explicou que as clientes preferem ver as peças em direto antes de decidir a compra.
If a train travels 180 kilometres in 2 hours and then 120 kilometres in 1 hour, its average speed over the whole journey is 300 / 3 = 100 kilometres per hour."""
IDS = T.encode(DOC, add_special_tokens=False).ids
