# instructions per basic block of a kernel's assembly, the big loops only: loops.py FILE
import sys, re, collections
t = open(sys.argv[1]).read().splitlines(); blocks = []; cur = ["top", []]
for l in t:
    s = l.strip(); m = re.match(r"^([A-Za-z_][\w.]*):", s)
    if m: blocks.append(cur); cur = [m.group(1), []]; continue
    if s and not s.startswith(("//", ".")): cur[1].append(s)
blocks.append(cur); op = lambda x: re.sub(r"^\([^)]*\)\s*", "", x).split()[0]
for n, b in blocks:
    if len(b) > 150:
        c = collections.Counter(op(x) for x in b); w = collections.Counter(int(re.search(r"\((\d+)\|", x).group(1)) for x in b if re.search(r"\((\d+)\|", x)); print(f"{n}: {len(b)} instructions; {dict(c.most_common(10))}; widths {dict(w.most_common(4))}; ends {b[-1][:60]}")
