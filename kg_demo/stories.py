"""Ready-made examples for the facts tab. Each is a real 2in query from the NELL995 test split with one wrong answer and one right
answer, picked (by hand, for readability) from the saved pairs of the final run. They illustrate; they are not a random sample.
Run `python stories.py` to print what every method does on each, with nothing revealed."""
import re

import ask

E = ask.E

# qid = index into the 2in test queries; x / y = the wrong and the right answer as NELL names (without category)
S = [
    dict(emoji="🏀", topic="Basketball", question="Who plays in the NBA but not for the Suns?", qid=3770,
         x="amare stoudemire", y="jerry stackhouse", X="Amar’e Stoudemire", Y="Jerry Stackhouse", A="the NBA", B="the Suns", va="plays in", vb="plays for"),
    dict(emoji="⚾", topic="Baseball", question="Who plays in the MLB but not for the Phillies?", qid=415,
         x="joe blanton", y="asdrubal cabrera", X="Joe Blanton", Y="Asdrúbal Cabrera", A="the MLB", B="the Phillies", va="plays in", vb="plays for"),
    dict(emoji="✈️", topic="Airlines", question="Who has an office in Las Vegas but not in New York?", qid=2145,
         x="continental", y="allegiant air", X="Continental", Y="Allegiant Air", A="Las Vegas", B="New York", va="office in", vb="office in"),
    dict(emoji="🐸", topic="Animals", question="What gets hunted by animals but not by pets?", qid=2924,
         x="guinea pigs", y="toads", X="Guinea pigs", Y="Toads", A="animals", B="pets", va="hunted by", vb="hunted by"),
    dict(emoji="👢", topic="Clothes", question="What goes with boots but not with shirts?", qid=3510,
         x="top", y="tunic", X="Top", Y="Tunic", A="boots", B="shirts", va="goes with", vb="goes with"),
    dict(emoji="🌆", topic="Cities", question="Which cities are in the USA but are not the capital of Georgia?", qid=1775,
         x="atlanta", y="san francisco", X="Atlanta", Y="San Francisco", A="the USA", B="Georgia", va="city in", vb="capital of"),
    dict(emoji="🦐", topic="Food", question="What is cooked with salt but is not a crop?", qid=2530,
         x="coconut", y="prawns", X="Coconut", Y="Prawns", A="salt", B="crops", va="cooked with", vb="is a kind of"),
    dict(emoji="💻", topic="Websites", question="Who competes with Google but not with YouTube?", qid=2446,
         x="facebook", y="ask", X="Facebook", Y="Ask.com", A="Google", B="YouTube", va="competes with", vb="competes with"),
    dict(emoji="🏈", topic="Football", question="Which teams play against the Cowboys but not the Packers?", qid=3737,
         x="minnesota vikings", y="philadelphia eagles", X="Vikings", Y="Eagles", A="the Cowboys", B="the Packers", va="plays against", vb="plays against"),
]


def resolve(s):
    q = E.queries()["2in"][s["qid"]]
    pos, neg = (q[0][0], q[0][1][0]), (q[1][0], q[1][1][0])
    A_ref, B_ref, A_obs, B_obs = E.REF.get(pos, set()), E.REF.get(neg, set()), E.OBS.get(pos, set()), E.OBS.get(neg, set())
    xs = sorted(e for e in A_ref & B_ref if ask.short(e) == s["x"] and e not in B_obs)
    ys = sorted(e for e in A_ref - B_ref if ask.short(e) == s["y"])
    assert xs and ys, f"{s['question']}: could not find the pair"
    return {**s, "pos": pos, "neg": neg, "ex": xs[0], "ey": ys[0]}


ALL = [resolve(s) for s in S]


def fact(atom, other):
    e, r = atom
    return (e, r, other) if r % 2 == 0 else (other, r - 1, e)


def edges(s):
    return {"xa": fact(s["pos"], s["ex"]), "xb": fact(s["neg"], s["ex"]), "ya": fact(s["pos"], s["ey"]), "yb": fact(s["neg"], s["ey"])}


def cards():
    return [{"id": i, "emoji": s["emoji"], "topic": s["topic"], "question": s["question"]} for i, s in enumerate(ALL)]


def norm(text):
    return " ".join(str(text).lower().split())


BY_NAME = {}
for e_ in E.OUT_RELS:
    BY_NAME.setdefault(ask.short(e_), []).append(e_)


def side(s, k, wanted):
    """One condition of the question ('a' = asked for, 'b' = but not). atom is the NELL (entity, relation) it corresponds to, or None
    if the user typed words the dataset does not have, in which case the model has nothing to guess with."""
    word0, thing0, atom0 = (s["va"], s["A"], s["pos"]) if k == "a" else (s["vb"], s["B"], s["neg"])
    wanted = wanted or {}
    word = " ".join(str(wanted.get("word") or word0).split())[:40]
    thing = " ".join(str(wanted.get("thing") or thing0).split())[:40]
    name = re.sub(r"^the ", "", norm(thing))
    atom = atom0 if (norm(word), norm(thing)) == (norm(word0), norm(thing0)) else None
    words = []
    for e in BY_NAME.get(name, []) or ([atom0[0]] if norm(thing) == norm(thing0) else []):
        for o in ask.options(e):
            text = o["text"]
            w = re.sub(r"( the)?$", "", text[: -len(ask.short(e))].strip()) if text.endswith(ask.short(e)) else ""
            if w and "connected to" not in w and w not in words:
                words.append(w)
            forms = {norm(f"{p}{word}{m} {name}") for p in ("", "is ") for m in ("", " the")}
            if atom is None and norm(text) in forms:
                atom = (e, o["r"])
    return {"word": word, "thing": thing, "atom": atom, "words": words[:15]}


def edge(sd, e, wanted):
    """One line between a node (e = entity id, or None for an invented node) and one condition. Three independent switches:
    true (is it so?), db (is it fed to the database?), ai (is it told to the model?). It counts only if its word is the question's word."""
    kind = ask.KIND.get(fact(sd["atom"], e)) if sd["atom"] is not None and e is not None else None
    base = {"studied": (True, True, True), "unseen": (True, True, True), "hidden": (True, False, False)}.get(kind, (False, False, False))
    wanted = wanted or {}
    word = " ".join(str(wanted.get("word") or sd["word"]).split())[:40]
    counts = norm(word) == norm(sd["word"])
    if not counts:
        base = (False, False, False)
    # "studied" (a training fact) is only information for the page: if the fact is not told, the model gives its own guess, like any other
    out = {"word": word, "counts": counts, "studied": counts and kind == "studied"}
    for key, default in zip(("true", "db", "ai"), base):
        out[key] = bool(wanted.get(key, default))
    return out


def query_text(sides):
    def slug(t):
        return re.sub(r"[^A-Za-z0-9_]+", "_", re.sub(r"^the ", "", norm(t))).strip("_") or "thing"
    def pattern(sd):
        if sd["atom"] is None:
            return f"?x :{slug(sd['word'])} :{slug(sd['thing'])}"
        e, r = sd["atom"]
        name, rel = ":" + slug(ask.short(e)), ":" + ask.REL_WORDS[r][1]
        return f"{name} {rel} ?x" if r % 2 == 0 else f"?x {rel} {name}"
    a, b = sides["a"], sides["b"]
    return "\n".join(["SELECT ?x WHERE {", f"  # x {a['word']} {a['thing']}", f"  {pattern(a)} .",
                      f"  # and it is NOT written down that x {b['word']} {b['thing']}", f"  FILTER NOT EXISTS {{ {pattern(b)} }}", "}"])


def show(i, nodes=(), q=None):
    """State of example i. q: {a: {word, thing}, b: {...}} to change the question. nodes: [{key, a, b}] with the wanted changes to each
    line; keys other than 'x' and 'y' are nodes the user added, with e (entity id, or null) and name. Nothing is stored or modified."""
    s = ALL[i]
    q = q or {}
    sides = {k: side(s, k, q.get(k)) for k in ("a", "b")}
    given = {str(n.get("key")): n for n in nodes}
    specs = [("x", s["ex"], s["X"]), ("y", s["ey"], s["Y"])]
    for key, n in given.items():
        if key in ("x", "y"):
            continue
        e = n.get("e")
        if e is None:
            name = str(n.get("name", "")).strip()[:40]
            if not name:
                raise ValueError("Give your node a name.")
        else:
            e = int(e)
            if not 0 <= e < E.D.NE:
                raise ValueError("unknown entity")
            if any(e == other for _, other, _ in specs):
                raise ValueError(f"{ask.short(e)} is already in the picture.")
            name = ask.short(e)
        specs.append((key, e, name))

    guess = {k: E.nell_atoms([sd["atom"]], "calrn", False)[0].double() if sd["atom"] is not None else None for k, sd in sides.items()}
    out = []
    for key, e, name in specs:
        n = given.get(key, {})
        ed = {k: edge(sides[k], e, n.get(k)) for k in ("a", "b")}
        has = {k: {f: ed[k]["counts"] and ed[k][f] for f in ("true", "db", "ai")} for k in ("a", "b")}
        v = {k: 1.0 if has[k]["ai"] else (float(guess[k][e]) if guess[k] is not None and e is not None else 0.0) for k in ("a", "b")}
        ai = v["a"] * (1 - v["b"])
        careful = 100 * v["b"] if has["a"]["ai"] and not has["b"]["ai"] else 0
        out.append({"key": key, "e": e, "name": name, **ed, "right": has["a"]["true"] and not has["b"]["true"],
                    "answered": has["a"]["db"] and not has["b"]["db"], "ai": ai, "fix": ai / (1 + careful)})

    sa, sb = sides["a"], sides["b"]
    same = all(sd["word"] == w and sd["thing"] == t for sd, w, t in ((sa, s["va"], s["A"]), (sb, s["vb"], s["B"])))
    return {"nodes": out, "query": query_text(sides), "emoji": s["emoji"],
            "question": s["question"] if same else f"Find “{sa['word']} {sa['thing']}”, but not “{sb['word']} {sb['thing']}”",
            "sides": {k: {"word": sd["word"], "thing": sd["thing"], "words": sd["words"], "guess": sd["atom"] is not None} for k, sd in sides.items()}}


if __name__ == "__main__":
    def line(d):
        x, y = d["nodes"][0], d["nodes"][1]
        v = lambda k: f"{'right' if y[k] > x[k] else 'WRONG'} {x[k]:.2f}/{y[k]:.2f}"
        return f"ai {v('ai')}   fix {v('fix')}"
    for i, s in enumerate(ALL):
        print(f"{s['emoji']} {s['question']}\n   {line(show(i))}")
    print(show(3)["query"])
