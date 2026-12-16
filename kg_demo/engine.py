"""Answer 2in / 3in style queries (A [AND A2] AND NOT B) with every method of the paper.
NELL995 mode imports the experiment code in ../kg_neg unchanged (same ComplEx checkpoint, same frozen CAL-RN, same graph access
as the final test run). Custom mode works on a small graph typed by the user."""
import os
import re
import sys
import threading
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
os.environ["KG_DS"] = "NELL-betae"
sys.path.insert(0, str(ROOT / "kg_neg"))



def _assemble_model():
    """The trained model is larger than GitHub's file limit, so it is stored in parts and joined on first run."""
    out = ROOT / "kg_neg" / "complex_r400_nell.pt"
    if out.exists():
        return
    import hashlib
    found = {p.name: p for p in ROOT.rglob("complex_r400_nell.pt.part*")}  # wherever in the repository they are
    parts = [found[name] for name in sorted(found)]
    print(f"First run: assembling the model from {len(parts)} parts...", flush=True)
    blob = b"".join(p.read_bytes() for p in parts)
    if hashlib.sha256(blob).hexdigest().upper() != "360130A3DB3E745EDA8E1CD9D92692BE55C712B94A8677B88F6BC2267E27C5CD":
        raise SystemExit("The model parts are incomplete or damaged. Download the repository again, including all complex_r400_nell.pt.part files.")
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(blob)
    tmp.replace(out)


_assemble_model()
import cqd_neg as C  # noqa: E402
import kgdata as D  # noqa: E402
import kgq as Q  # noqa: E402
import safe_data as S  # noqa: E402

D.refit_calrn(set(), "paired_nell")  # the frozen calibrator of the final run (run_final_O.ps1: --calib=paired_nell)
SPLIT = "test"                       # observed = train + valid, reference = train + valid + test
OBS, REF = D.KNOWN[SPLIT], D.REF[SPLIT]
ID2ENT, ID2REL = S.load("id2ent.pkl"), S.load("id2rel.pkl")


def nice_ent(i):
    s = str(ID2ENT[i]).replace("concept_", "").replace("concept:", "")
    return s


def nice_rel(i):
    s = str(ID2REL[i])
    inv = s.startswith("-") or s.endswith("_reverse")
    s = s.lstrip("+-").replace("concept:", "").replace("concept_", "").replace("_reverse", "")
    return s + (" (inverse)" if inv else "")


ENT_NAMES = [nice_ent(i) for i in range(D.NE)]
OUT_RELS = {}
for (h_, r_), t_ in OBS.items():
    if t_:
        OUT_RELS.setdefault(h_, []).append((r_, len(t_)))


def search_entities(text, limit=30):
    words = text.lower().split()
    hits = [(i not in OUT_RELS, len(n), i) for i, n in enumerate(ENT_NAMES) if all(w in n.lower() for w in words)]
    return [{"id": i, "name": ENT_NAMES[i]} for _, _, i in sorted(hits)[:limit]]


def relations_of(e):
    return [{"id": r, "name": nice_rel(r), "n": n} for r, n in sorted(OUT_RELS.get(e, []), key=lambda x: -x[1])]


_uq = None


def ultra():
    global _uq
    if _uq is None:
        import ultra_bridge as UB
        _uq = UB.UQ(D.TRAIN + D.VALID, D.NE, S.NR_DS, batch=4)
    return _uq


def nell_atoms(rows, base, known):
    h = torch.tensor([a for a, _ in rows])
    r = torch.tensor([b for _, b in rows])
    with torch.no_grad():
        p = D.base(C.raw(h, r), base, h, r, SPLIT)
    return D.known_one(p, rows, SPLIT) if known else p


def sugeno(b, lam):
    return (1 - b) / (1 + lam * b)


def pack(methods, pos_obs, pos_ref, neg_obs, neg_ref, names, n, top=10):
    """methods: list of dict(key, name, note, a, b, s) with s = None for SPARQL. pos_* / neg_*: list of sets / a set."""
    A_obs = set.intersection(*[set(x) for x in pos_obs])
    A_ref = set.intersection(*[set(x) for x in pos_ref])
    truth = A_ref - neg_ref
    excl = A_ref & neg_ref

    def ev(e, obs, ref):
        return "stored" if e in obs else ("hidden" if e in ref else "absent")

    def info(e):
        return {"id": int(e), "name": names[e], "label": "answer" if e in truth else ("excluded" if e in excl else "nomatch"),
                "pos": [ev(e, o, r) for o, r in zip(pos_obs, pos_ref)], "neg": ev(e, neg_obs, neg_ref)}

    t_sorted = sorted(truth, key=lambda e: (e in A_obs, names[e]))
    x_sorted = sorted(excl, key=lambda e: (e in neg_obs, e not in A_obs, names[e]))
    watch = t_sorted[:15] + x_sorted[:15]
    out = []
    for m in methods:
        d = {"key": m["key"], "name": m["name"], "note": m["note"]}
        if m.get("s") is None:
            ret = sorted(A_obs - neg_obs, key=lambda e: names[e])
            d["kind"] = "set"
            d["count"] = len(ret)
            d["top"] = [info(e) for e in ret[:top]]
            d["watch"] = {int(e): ("returned" if e in set(ret) else "not returned") for e in watch}
        else:
            s = m["s"].double()
            d["kind"] = "ranking"
            idx = torch.topk(s, min(top, n)).indices.tolist()
            d["top"] = [dict(info(e), score=float(s[e]), a=float(m["a"][e]), b=float(m["b"][e])) for e in idx]
            d["watch"] = {}
            for e in watch:
                gt, eq = int((s > s[e]).sum()), int((s == s[e]).sum()) - 1
                d["watch"][int(e)] = {"rank": 1 + gt + eq / 2, "score": float(s[e]), "a": float(m["a"][e]), "b": float(m["b"][e])}
        out.append(d)
    return {"methods": out, "watch": [info(e) for e in watch], "n_answers": len(truth), "n_excluded": len(excl), "n_entities": n}


def answer_nell(pos, neg, lam, use_uq):
    pos = [(int(h), int(r)) for h, r in pos]
    neg = (int(neg[0]), int(neg[1]))
    for h, r in pos + [neg]:
        if not (0 <= h < D.NE and 0 <= r < S.NR_DS):
            raise ValueError("unknown entity or relation id")

    def ab(base, known):
        return nell_atoms(pos, base, known).prod(0).double(), nell_atoms([neg], base, known)[0].double()

    M = [{"key": "sparql", "name": "SPARQL", "note": "FILTER NOT EXISTS on the stored graph. No ranking.", "s": None}]

    def add(key, name, note, a, b, nb):
        M.append({"key": key, "name": name, "note": note, "a": a, "b": b, "s": a * nb})

    a, b = ab("softmax", False)
    add("g1", "CQD (G1)", "softmax scores, no stored facts", a, b, 1 - b)
    a, b = ab("calrn", False)
    add("g4", "CAL-RN (G4)", "calibrated scores, no stored facts", a, b, 1 - b)
    a, b = ab("softmax", True)
    add("g5", "CQD + known (G5)", "softmax, stored facts = 1", a, b, 1 - b)
    a, b = ab("ckgc", False)
    add("ckgc", "CKGC-lite", "answer-count scaling, stored facts = 1", a, b, 1 - b)
    a, b = ab("qto_common", False)
    add("qto", "QTO", "QTO calibration, negation scale 6, stored facts = 1", a, b, Q.make_neg("qto", D.QTO_HP["neg_scale"])(b))
    if use_uq:
        p = ultra().project([h for h, _ in pos + [neg]], [r for _, r in pos + [neg]]).double()
        a, b = p[:-1].prod(0), p[-1]
        add("uq", "UltraQuery", "graph foundation model, no known=1 rule", a, b, 1 - b)
    a, b = ab("calrn", True)
    add("g8", "G8", "CAL-RN, stored facts = 1, negation 1 - b", a, b, 1 - b)
    add("sugeno", f"G8 + Sugeno (λ={lam:g})", "stronger negation for every entity", a, b, sugeno(b, lam))
    pos_obs, pos_ref = [OBS.get(k, set()) for k in pos], [REF.get(k, set()) for k in pos]
    neg_obs, neg_ref = OBS.get(neg, set()), REF.get(neg, set())
    phi = torch.zeros(D.NE, dtype=torch.float64)
    flagged = list(set.intersection(*[set(x) for x in pos_obs]) - neg_obs)
    if flagged:
        phi[flagged] = 1.0
    add("ecn", f"ECN, ours (λ={lam:g})", "stronger negation only where the positive facts are stored and the excluding fact is not",
        a, b, (1 - b) / (1 + lam * phi * b))
    return pack(M, pos_obs, pos_ref, neg_obs, neg_ref, ENT_NAMES, D.NE)


def explain_nell(pos, neg, lam, k):
    """Does negation fail on this query, and do the paper's suggestions help? Base = G8. A pair (x excluded only by a hidden fact,
    y true answer) is right when y scores strictly above x. All pairs of the query are counted."""
    pos = [(int(h), int(r)) for h, r in pos]
    neg = (int(neg[0]), int(neg[1]))
    for h, r in pos + [neg]:
        if not (0 <= h < D.NE and 0 <= r < S.NR_DS):
            raise ValueError("unknown entity or relation id")
    a = nell_atoms(pos, "calrn", True).prod(0).double()
    b = nell_atoms([neg], "calrn", True)[0].double()
    pos_obs, pos_ref = [set(OBS.get(t, set())) for t in pos], [set(REF.get(t, set())) for t in pos]
    neg_obs, neg_ref = set(OBS.get(neg, set())), set(REF.get(neg, set()))
    A_obs, A_ref = set.intersection(*pos_obs), set.intersection(*pos_ref)
    truth = sorted(A_ref - neg_ref)
    hid = sorted((A_ref & neg_ref) - neg_obs)
    flagged = A_obs - neg_obs
    phi = torch.zeros(D.NE, dtype=torch.float64)
    if flagged:
        phi[list(flagged)] = 1.0
    checked = sorted(flagged, key=lambda e: (-float(b[e]), e))[:k]
    confirmed = [e for e in checked if e in neg_ref]
    bv = b.clone()
    if confirmed:
        bv[confirmed] = 1.0
    scores = [("none", "No fix", a * (1 - b)),
              ("sugeno", f"Stronger negation everywhere (Sugeno, λ={lam:g})", a * sugeno(b, lam)),
              ("ecn", f"Our negation, only where needed (ECN, λ={lam:g})", a * (1 - b) / (1 + lam * phi * b)),
              ("verify", f"Our verification step (check the {k} riskiest facts)", a * (1 - bv))]

    def klass(x, y):
        return {(True, True): "P1", (True, False): "P2a", (False, True): "P2b", (False, False): "P3"}[(x in A_obs, y in A_obs)]

    pairs = {}
    for x in hid:
        for y in truth:
            pairs.setdefault(klass(x, y), []).append((x, y))
    out = []
    for key, name, s in scores:
        classes = {c: {"right": int(sum(bool(s[y] > s[x]) for x, y in p)), "total": len(p)} for c, p in pairs.items()}
        top = torch.topk(s, 10).indices.tolist()
        out.append({"key": key, "name": name, "classes": classes,
                    "right": sum(c["right"] for c in classes.values()), "total": sum(c["total"] for c in classes.values()),
                    "top_good": sum(e in A_ref and e not in neg_ref for e in top), "top_bad": sum(e in A_ref and e in neg_ref for e in top),
                    "scores": {int(e): float(s[e]) for e in set(hid) | set(truth)}})

    def ent(e):
        return {"id": int(e), "name": ENT_NAMES[e], "stored": e in A_obs, "a": float(a[e]), "b": float(b[e])}

    base = scores[0][2]
    default = None
    if hid and truth:
        idx = {n: i for i, n in enumerate(ENT_NAMES)}
        paper = (idx.get("clothing_top"), idx.get("clothing_tunic"))
        if paper[0] in hid and paper[1] in truth:
            default = paper
        else:  # first failing pair, most interesting class first; no look at whether any fix helps
            for c in ("P2a", "P1", "P3", "P2b"):
                bad = [(x, y) for x, y in pairs.get(c, []) if not base[y] > base[x]]
                if bad:
                    default = bad[0]
                    break
            if default is None:
                default = (hid[0], truth[0])
    return {"excluded": [ent(e) for e in hid], "answers": [ent(e) for e in truth], "methods": out,
            "default": [int(v) for v in default] if default else None,
            "checked": [{"name": ENT_NAMES[e], "confirmed": e in neg_ref} for e in checked],
            "sparql_returns": [int(e) for e in A_obs - neg_obs if e in set(hid) | set(truth)]}


def random_testable():
    for _ in range(500):
        q = random_query()
        pos = [(p["e"], p["r"]) for p in q["pos"]]
        neg = (q["neg"]["e"], q["neg"]["r"])
        A = set.intersection(*[set(REF.get(t, set())) for t in pos])
        if A - REF.get(neg, set()) and (A & REF.get(neg, set())) - OBS.get(neg, set()):
            return q
    raise ValueError("no suitable query found, try again")


EXAMPLES = [("2in", 3510, "Clothing that goes with boots but not with shirts", "the paper's running example (P2a)"),
            ("2in", 3737, "Teams the Cowboys play against, not the Packers", "Fig. 1(a): excluding fact is stored"),
            ("2in", 292, "Things cooked with pepper, not cut into cubes", "Fig. 1(b): hidden, P1"),
            ("2in", 1423, "Proxies for New Jersey, not where 'american' is", "Fig. 1(d): hidden, P2b")]
_queries = None


def split_query(q, typ):
    if typ == "2in":
        return [[q[0][0], q[0][1][0]]], [q[1][0], q[1][1][0]]
    return [[q[0][0], q[0][1][0]], [q[1][0], q[1][1][0]]], [q[2][0], q[2][1][0]]


def describe(pos, neg, title, note):
    f = lambda h, r: {"e": int(h), "ename": ENT_NAMES[h], "r": int(r), "rname": nice_rel(r)}
    return {"title": title, "note": note, "pos": [f(*p) for p in pos], "neg": f(*neg)}


def queries():
    global _queries
    if _queries is None:
        _queries = C.by_type(SPLIT)
    return _queries


def examples():
    out = []
    for typ, i, title, note in EXAMPLES:
        pos, neg = split_query(queries()[typ][i], typ)
        out.append(describe(pos, neg, title, note))
    return out


def random_query():
    rng = np.random.default_rng()
    typ = ["2in", "3in"][rng.integers(2)]
    qs = queries()[typ]
    i = int(rng.integers(len(qs)))
    pos, neg = split_query(qs[i], typ)
    return describe(pos, neg, f"Test query {typ}:{i}", "random BetaE test query")


# ------------------------------------------------------------------ custom graphs
def parse_graph(text):
    obs, ref, guess = set(), set(), {}
    for ln, line in enumerate(text.splitlines(), 1):
        line = line.split("#")[0].strip()
        if not line:
            continue
        mark = line[0] if line[0] in "?~" else ""
        tok = line[len(mark):].split()
        p = None
        if len(tok) == 4 and re.fullmatch(r"[01]?(\.\d+)?", tok[3]):
            p = float(tok.pop())
        if len(tok) != 3 or (p is not None and not 0 <= p <= 1):
            raise ValueError(f"Line {ln}: expected  [?|~] subject relation object [score between 0 and 1]  (no spaces inside names)")
        t = tuple(tok)
        if mark != "~":
            ref.add(t)
        if not mark:
            obs.add(t)
        if p is not None:
            guess[t] = p
    if not obs:
        raise ValueError("The graph needs at least one stored fact (a line without ? or ~).")
    if len(obs) > 20000:
        raise ValueError("Keep it under 20,000 facts.")
    return obs, ref, guess


_trained = {}


def train_tiny(obs, ents, rels):
    key = frozenset(obs)
    if key in _trained:
        return _trained[key]
    ei, ri = {e: i for i, e in enumerate(ents)}, {r: i for i, r in enumerate(rels)}
    nr = len(rels)
    rows = {}
    for h, r, t in obs:
        rows.setdefault((ei[h], ri[r]), set()).add(ei[t])
        rows.setdefault((ei[t], ri[r] + nr), set()).add(ei[h])
    keys = list(rows)
    Y = torch.zeros(len(keys), len(ents))
    for j, k in enumerate(keys):
        Y[j, list(rows[k])] = 1
    H, R_ = torch.tensor([k[0] for k in keys]), torch.tensor([k[1] for k in keys])
    g = torch.Generator().manual_seed(0)
    dim = 32
    E = (torch.randn(len(ents), 2 * dim, generator=g) * 0.1).requires_grad_()
    W = (torch.randn(2 * nr, 2 * dim, generator=g) * 0.1).requires_grad_()

    def scores(h, r):
        a, b = E[h].chunk(2, 1)
        c, d = W[r].chunk(2, 1)
        return torch.cat([a * c - b * d, a * d + b * c], 1) @ E.t()

    with torch.enable_grad():
        opt = torch.optim.Adam([E, W], lr=0.05, weight_decay=1e-4)
        for _ in range(300):
            opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(scores(H, R_), Y).backward()
            opt.step()

    def predict(h, r):
        with torch.no_grad():
            return torch.sigmoid(scores(torch.tensor([h]), torch.tensor([r]))[0]).double()

    if len(_trained) > 8:
        _trained.clear()
    _trained[key] = predict
    return predict


def answer_custom(text, atoms, neg_atom, lam, mode, default):
    """atoms / neg_atom: {"entity", "relation", "dir"}; dir 'out' = entity relation ?x, 'in' = ?x relation entity."""
    obs, ref, guess = parse_graph(text)
    every = obs | ref | set(guess)
    ents = sorted({x for h, _, t in every for x in (h, t)})
    rels = sorted({r for _, r, _ in every})
    if len(ents) > 5000:
        raise ValueError("Keep it under 5,000 entities.")

    def triple(at, x):
        return (at["entity"], at["relation"], x) if at["dir"] == "out" else (x, at["relation"], at["entity"])

    for at in atoms + [neg_atom]:
        if at["entity"] not in ents or at["relation"] not in rels:
            raise ValueError(f"'{at['entity']}' or '{at['relation']}' does not appear in the graph.")
    ei = {e: i for i, e in enumerate(ents)}
    predict = train_tiny(obs, ents, rels) if mode == "train" else None

    def atom(at, known):
        if predict is not None:
            p = predict(ei[at["entity"]], rels.index(at["relation"]) + (len(rels) if at["dir"] == "in" else 0)).clone()
        else:
            p = torch.tensor([guess.get(triple(at, x), default) for x in ents], dtype=torch.float64)
        if known:
            for x in ents:
                if triple(at, x) in obs:
                    p[ei[x]] = 1.0
        return p

    def ab(known):
        return torch.stack([atom(t, known) for t in atoms]).prod(0), atom(neg_atom, known)

    def members(at, g):
        return {ei[x] for x in ents if triple(at, x) in g}

    M = [{"key": "sparql", "name": "SPARQL", "note": "FILTER NOT EXISTS on the stored facts. No ranking.", "s": None}]

    def add(key, name, note, a, b, nb):
        M.append({"key": key, "name": name, "note": note, "a": a, "b": b, "s": a * nb})

    if predict is not None:
        a, b = ab(False)
        add("raw", "Neural only", "small ComplEx trained on your stored facts, no stored facts at query time", a, b, 1 - b)
    a, b = ab(True)
    add("known", "Neural + known", "stored facts = 1, negation 1 - b (the G8 recipe)", a, b, 1 - b)
    add("sugeno", f"+ Sugeno (λ={lam:g})", "stronger negation for every entity", a, b, sugeno(b, lam))
    pos_obs, pos_ref = [members(t, obs) for t in atoms], [members(t, ref) for t in atoms]
    neg_obs, neg_ref = members(neg_atom, obs), members(neg_atom, ref)
    phi = torch.zeros(len(ents), dtype=torch.float64)
    flagged = list(set.intersection(*pos_obs) - neg_obs)
    if flagged:
        phi[flagged] = 1.0
    add("ecn", f"ECN, ours (λ={lam:g})", "stronger negation only where the positive facts are stored and the excluding fact is not",
        a, b, (1 - b) / (1 + lam * phi * b))
    return pack(M, pos_obs, pos_ref, neg_obs, neg_ref, ents, len(ents))


LOCK = threading.Lock()
