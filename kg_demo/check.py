"""Does the demo compute the same numbers as the final experiment run? Compares against the saved scores in
kg_neg/O_followup_examples.md for the paper's running example (query 2in:3510). Usage: python check.py"""
import time

import engine as E

pos, neg = E.split_query(E.queries()["2in"][3510], "2in")
t0 = time.time()
r = E.answer_nell(pos, neg, 10.0, False)
print(f"query took {time.time() - t0:.1f} s")
w = {x["name"]: x["id"] for x in r["watch"]}
idx = {n: i for i, n in enumerate(E.ENT_NAMES)}
x, y = idx["clothing_top"], idx["clothing_tunic"]
a, b = E.nell_atoms([tuple(pos[0])], "calrn", True)[0].double(), E.nell_atoms([tuple(neg)], "calrn", True)[0].double()
ok = True
for label, got, want in [("a(top)", a[x], 1.0), ("b(top)", b[x], 0.1717), ("a(tunic)", a[y], 0.3496), ("b(tunic)", b[y], 0.004619),
                         ("G8 s(top)", a[x] * (1 - b[x]), 0.8283), ("G8 s(tunic)", a[y] * (1 - b[y]), 0.3479),
                         ("ECN10 s(top)", a[x] * (1 - b[x]) / (1 + 10 * b[x]), 0.3049)]:
    good = abs(float(got) - want) < 6e-4
    ok &= good
    print(f"{label:14s} demo {float(got):.6f}   paper {want:<9} {'ok' if good else 'MISMATCH'}")
print("ALL MATCH" if ok else "SOME VALUES DIFFER")
