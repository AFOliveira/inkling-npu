# attention as two kernels, one per thread count, instead of one that finds out while running
c = F["gpu.cl"]; i = c.index("SG kernel void attn("); j = c.index("// attention output -> residual part", i); k = c[i:j]
k = k.replace("ns = get_num_sub_groups(), ", "").replace("16 / ns", "16 / NS").replace("ns == 8", "NS == 8").replace("c += ns", "c += NS"); import re; assert not re.search(r"\bns\b", k), re.findall(r".{20}\bns\b.{10}", k)
defs = [l for l in k.splitlines() if l.startswith("#define")]; body = "\n".join(l for l in k.splitlines() if not l.startswith("#define")); head, rest = body.split("{", 1)
F["gpu.cl"] = c[:i] + "\n".join(defs) + "\n#define ATTN(name, NS) SG kernel void name" + (head[len("SG kernel void attn"):] + "{" + rest).rstrip().replace("\n", " \\\n") + "\nATTN(attn, 16)\nATTN(attn8, 8)\n" + c[j:]
py('[add("attn", (Q, KC,', '[add("attn" if n == 16 else "attn8", (Q, KC,')
