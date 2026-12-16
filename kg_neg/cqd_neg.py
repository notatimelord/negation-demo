"""CQD-Beam for BetaE negation queries, with the variants in kg_neg_prereg.md.
Usage:
  python cqd_neg.py select   -> choose k and normalisation per type on validation queries (writes cqd_choice.json)
  python cqd_neg.py test     -> score test queries once with the chosen settings (writes kg_neg_results.md)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from safe_data import NE_DS, NR_DS, STRUCT, TAG, load, triples

torch.set_grad_enabled(False)
HERE = Path(__file__).resolve().parent
NE = NE_DS
CK = torch.load(HERE / f"complex_r400{TAG}.pt")
E, W, R = CK["E"], CK["W"], CK["R"]
TYPES = ["2in", "3in", "inp", "pin", "pni"]
NORMS = ["sigmoid", "minmax", "softmax", "qto"]
rng = np.random.default_rng(11)

# graphs: training graph (for QTO counts, functionality) and full graph (for answer sets)
train = triples("train")
full = train + triples("valid") + triples("test")
tails_train = defaultdict(set)
for h, r, t in train:
    tails_train[(h, r)].add(t)
tails_full = defaultdict(set)
for h, r, t in full:
    tails_full[(h, r)].add(t)
NT = {k: len(v) for k, v in tails_train.items()}


def raw(h, r):
    """raw ComplEx scores [n, NE] for anchors h and relations r (1-D tensors)."""
    eh, wr = E[h], W[r]
    a, b, c, d = eh[:, :R], eh[:, R:], wr[:, :R], wr[:, R:]
    return torch.cat([a * c - b * d, a * d + b * c], 1) @ E.t()


def norm(x, kind, h=None, r=None):
    if kind == "sigmoid":
        return torch.sigmoid(x)
    if kind == "minmax":
        lo, hi = x.min(1, keepdim=True).values, x.max(1, keepdim=True).values
        return (x - lo) / (hi - lo + 1e-9)
    p = torch.softmax(x, 1)
    if kind == "softmax":
        return p
    n = torch.tensor([max(1, NT.get((int(a), int(b)), 0)) for a, b in zip(h, r)], dtype=p.dtype)
    return (p * n[:, None]).clamp(max=1.0)


def atom(h, r, kind):
    h = torch.as_tensor(h)
    r = torch.as_tensor(r)
    return norm(raw(h, r), kind, h, r)


def chain(e, r1, r2, kind, k):
    """score of t for e -r1-> v -r2-> t, beam over top-k v (product t-norm, max over v)."""
    s1 = atom([e], [r1], kind)[0]
    v = torch.topk(s1, k)
    s2 = atom(v.indices, torch.full((k,), r2), kind)
    return (v.values[:, None] * s2).max(0).values


def fwd(nodes, s, r, kind, k):
    """project a scored set s (over entities) through relation r with beam k."""
    v = torch.topk(s, k)
    return (v.values[:, None] * atom(v.indices, torch.full((k,), r), kind)).max(0).values


# ------------------------------------------------------------------ query scoring
def score(q, typ, kind, k, variant="full", negfun=None):
    """variant: full | dropped. negfun(a, r, kind) -> negated-atom score vector (default 1 - s)."""
    neg = negfun or (lambda a, r, kd: 1 - atom([a], [r], kd)[0])
    if typ == "2in":
        (a1, (r1,)), (a2, (r2, _)) = q
        s = atom([a1], [r1], kind)[0]
        return s if variant == "dropped" else s * neg(a2, r2, kind)
    if typ == "3in":
        (a1, (r1,)), (a2, (r2,)), (a3, (r3, _)) = q
        s = atom([a1, a2], [r1, r2], kind).prod(0)
        return s if variant == "dropped" else s * neg(a3, r3, kind)
    if typ == "inp":
        ((a1, (r1,)), (a2, (r2, _))), (r3,) = q
        s = atom([a1], [r1], kind)[0]
        if variant != "dropped":
            s = s * neg(a2, r2, kind)
        return fwd(None, s, r3, kind, k)
    if typ == "pin":
        (a1, (r1, r2)), (a3, (r3, _)) = q
        c = chain(a1, r1, r2, kind, k)
        return c if variant == "dropped" else c * neg(a3, r3, kind)
    if typ == "pni":
        (a1, (r1, r2, _)), (a3, (r3,)) = q
        s = atom([a3], [r3], kind)[0]
        return s if variant == "dropped" else s * (1 - chain(a1, r1, r2, kind, k))
    raise ValueError(typ)


def ranks_mrr(s, hard, easy):
    s = s.clone()
    allans = list(hard | easy)
    hard_l = list(hard)
    tgt = s[hard_l].clone()
    s[allans] = -1e9
    rk = (s[None, :] > tgt[:, None]).sum(1) + 1
    return float((1.0 / rk.float()).mean())


def excl_auc(s, hard, X):
    """share of (hard answer, excluded entity) pairs with the answer scored higher; ties count half."""
    if not X or not hard:
        return np.nan
    a = s[list(hard)].double().numpy()
    x = np.sort(s[list(X)].double().numpy())
    lo = np.searchsorted(x, a, side="left")
    hi = np.searchsorted(x, a, side="right")
    return float(((lo + 0.5 * (hi - lo)) / len(x)).mean())


_ANS, _POS = {}, {}


def answers(split):
    if split not in _ANS:
        _ANS[split] = (load(f"{split}-hard-answers.pkl"), load(f"{split}-easy-answers.pkl"))
    return _ANS[split]


def positive_cached(q, typ):
    if (q, typ) not in _POS:
        _POS[(q, typ)] = positive_part(q, typ)
    return _POS[(q, typ)]


# ------------------------------------------------------------------ positive-part answers on the full graph
def proj(S, r):
    out = set()
    for e in S:
        out |= tails_full.get((e, r), set())
    return out


def positive_part(q, typ):
    if typ == "2in":
        (a1, (r1,)), _ = q
        return proj({a1}, r1)
    if typ == "3in":
        (a1, (r1,)), (a2, (r2,)), _ = q
        return proj({a1}, r1) & proj({a2}, r2)
    if typ == "inp":
        ((a1, (r1,)), _), (r3,) = q
        return proj(proj({a1}, r1), r3)
    if typ == "pin":
        (a1, (r1, r2)), _ = q
        return proj(proj({a1}, r1), r2)
    if typ == "pni":
        _, (a3, (r3,)) = q
        return proj({a3}, r3)


def negated_atom(q, typ):
    if typ == "2in":
        return q[1][0], q[1][1][0]
    if typ == "3in":
        return q[2][0], q[2][1][0]
    if typ == "inp":
        return q[0][1][0], q[0][1][1][0]
    if typ == "pin":
        return q[1][0], q[1][1][0]
    return None


def by_type(split):
    qs = load(f"{split}-queries.pkl")
    return {STRUCT[s]: list(v) for s, v in qs.items() if STRUCT.get(s) in TYPES}


# ------------------------------------------------------------------ functional relations and rewrite evidence
pred_train = defaultdict(set)
for h, r, t in train:
    pred_train[(t, r)].add(h)
_cnt = defaultdict(list)
for (t, rr), v in pred_train.items():
    _cnt[rr].append(len(v) == 1)
func_share = {r: (float(np.mean(_cnt[r])) if _cnt[r] else np.nan) for r in range(NR_DS)}
FUNC = {r for r, v in func_share.items() if v == v and v >= 0.9}
_P = {}


def other_pred_evidence(r, kind):
    """P(V) = max over h != a of norm(s(V, r^-1, h)); returns (best value, argmax h, second value) per V."""
    key = (r, kind)
    if key not in _P:
        ri = r ^ 1
        b1, i1, b2 = [], [], []
        for i in range(0, NE, 1000):
            v = torch.arange(i, min(i + 1000, NE))
            s = atom(v, torch.full((len(v),), ri), kind)
            t2 = torch.topk(s, 2, dim=1)
            b1.append(t2.values[:, 0])
            i1.append(t2.indices[:, 0])
            b2.append(t2.values[:, 1])
        _P[key] = (torch.cat(b1), torch.cat(i1), torch.cat(b2))
    b1, i1, b2 = _P[key]
    return b1, i1, b2


def neg_rw(a, r, kind):
    b1, i1, b2 = other_pred_evidence(r, kind)
    return torch.where(i1 == a, b2, b1)


def neg_max(a, r, kind):
    return torch.maximum(1 - atom([a], [r], kind)[0], neg_rw(a, r, kind))


# ------------------------------------------------------------------ modes
def evaluate(split, typ, kind, k, n=None, variant="full", negfun=None, qs=None):
    qs = qs if qs is not None else by_type(split)[typ]
    if n:
        qs = [qs[i] for i in rng.choice(len(qs), min(n, len(qs)), replace=False)]
    hard_all, easy_all = answers(split)
    out = []
    for q in qs:
        s = score(q, typ, kind, k, variant, negfun)
        hard, easy = hard_all[q], easy_all[q]
        pos = positive_cached(q, typ)
        X = pos - (hard | easy)
        hauc = np.nan
        if typ in ("2in", "3in"):  # amendment: excluded entities that also need a missing positive link
            patoms = [q[0]] if typ == "2in" else [q[0], q[1]]
            Xh = {x for x in X if any(x not in tails_train.get((a, rr[0]), set()) for a, rr in patoms)}
            hauc = excl_auc(s, hard, Xh)
        out.append(dict(q=q, mrr=ranks_mrr(s, hard, easy), auc=excl_auc(s, hard, X), hauc=hauc,
                        share=len(X) / max(1, len(pos)), nx=len(X), npos=len(pos)))
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "select":
        ch = {}
        for typ in TYPES:
            best = {}
            for kind in NORMS:
                for k in ([16] if typ in ("2in", "3in") else [16, 64]):
                    m = np.mean([x["mrr"] for x in evaluate("valid", typ, kind, k, n=1000)])
                    print(f"{typ} {kind} k={k}: valid MRR {m:.4f}", flush=True)
                    best[(kind, k)] = m
            sn = max(((kd, k) for kd, k in best if kd != "qto"), key=lambda x: best[x])
            qt = max(((kd, k) for kd, k in best if kd == "qto"), key=lambda x: best[x])
            ch[typ] = {"SN": list(sn), "QTO": list(qt), "valid": {f"{kd} k={k}": v for (kd, k), v in best.items()}}
        json.dump(ch, open(HERE / f"cqd_choice{TAG}.json", "w"), indent=1)
        print(json.dumps(ch, indent=1))
    elif mode == "test":
        ch = json.load(open(HERE / ("cqd_choice_smoke.json" if "--smoke" in sys.argv else f"cqd_choice{TAG}.json")))
        OUT = []

        def say(s=""):
            print(s, flush=True)
            OUT.append(s)

        def bci(v):
            v = np.asarray([x for x in v if x == x])
            b = [rng.choice(v, len(v)).mean() for _ in range(1000)]
            return f"{v.mean():.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]"

        mean = lambda L, key: float(np.nanmean([x[key] for x in L]))
        SPLIT = "valid" if "--smoke" in sys.argv else "test"  # smoke: 20 validation queries per type, nothing saved
        test = by_type(SPLIT)
        if SPLIT == "valid":
            test = {t: v[:20] for t, v in test.items()}
        say("# Negation in knowledge-graph query answering (predictions: kg_neg_prereg.md)")
        say()
        say(f"Link predictor: ComplEx-N3 rank {R}, epoch {CK['epoch']}, 1p validation filtered MRR {CK['valid_mrr']:.4f}"
            + ("  (below 0.25: absolute numbers not comparable with published ones)" if CK["valid_mrr"] < 0.25 else ""))
        say(f"Settings chosen on validation queries: {json.dumps({t: {'SN': ch[t]['SN'], 'QTO': ch[t]['QTO']} for t in TYPES})}")
        say()
        say("## Test 3: is negation actually tested?")
        say()
        say("| type | median exclusion share | SN full MRR | SN dropped MRR | dropped / full | QTO full MRR | QTO dropped MRR | "
            "QTO full excl. AUC | QTO dropped excl. AUC |")
        say("|---|---|---|---|---|---|---|---|---|")
        R3 = {}
        for typ in TYPES:
            sn, qt = ch[typ]["SN"], ch[typ]["QTO"]
            fs = evaluate(SPLIT,typ, sn[0], sn[1], qs=test[typ])
            ds = evaluate(SPLIT,typ, sn[0], sn[1], variant="dropped", qs=test[typ])
            fq = evaluate(SPLIT,typ, qt[0], qt[1], qs=test[typ])
            dq = evaluate(SPLIT,typ, qt[0], qt[1], variant="dropped", qs=test[typ])
            R3[typ] = (fs, ds, fq, dq)
            say(f"| {typ} | {np.median([x['share'] for x in fs]):.1%} | {mean(fs, 'mrr'):.4f} | {mean(ds, 'mrr'):.4f} | "
                f"{mean(ds, 'mrr') / max(mean(fs, 'mrr'), 1e-9):.2f} | {mean(fq, 'mrr'):.4f} | {mean(dq, 'mrr'):.4f} | "
                f"{mean(fq, 'auc'):.3f} | {mean(dq, 'auc'):.3f} |")
        h6 = sum(np.median([x["share"] for x in R3[t][0]]) < 0.2 for t in TYPES)
        h7 = sum(mean(R3[t][1], "mrr") >= 0.8 * mean(R3[t][0], "mrr") for t in TYPES)
        sens_f = [x["auc"] for t in TYPES for x in R3[t][2] if x["share"] >= 0.5]
        sens_d = [x["auc"] for t in TYPES for x in R3[t][3] if x["share"] >= 0.5]
        say()
        say(f"- H6 median exclusion share < 20% for â‰¥ 3 of 5 types: {h6}/5 â†’ {'held' if h6 >= 3 else 'FAILED'}")
        say(f"- H7 dropped keeps â‰¥ 80% of full MRR (SN) for â‰¥ 4 of 5 types: {h7}/5 â†’ {'held' if h7 >= 4 else 'FAILED'}")
        d8 = np.nanmean(sens_f) - np.nanmean(sens_d)
        say(f"- H8 on negation-sensitive queries ({len(sens_f)}), QTO full âˆ’ dropped exclusion AUC â‰¥ 0.10: "
            f"{np.nanmean(sens_f):.3f} vs {np.nanmean(sens_d):.3f} ({d8:+.3f}) â†’ {'held' if d8 >= 0.10 else 'FAILED'}")
        say("- Amendment, hard exclusion AUC (2in/3in): " + "; ".join(
            f"{t} SN full {mean(R3[t][0], 'hauc'):.3f} / dropped {mean(R3[t][1], 'hauc'):.3f}, QTO full {mean(R3[t][2], 'hauc'):.3f} / "
            f"dropped {mean(R3[t][3], 'hauc'):.3f}" for t in ("2in", "3in")))

        say()
        say("## Why softmax negation fails (2in, 3in)")
        sm, q2 = [], []
        for typ in ("2in", "3in"):
            s_ = evaluate(SPLIT,typ, "softmax", 16, qs=test[typ])
            for x in s_:
                a, r = negated_atom(x["q"], typ)
                x["nt"] = NT.get((a, r), 0)
            sm += s_
            q2 += R3[typ][2]
        rho = spearmanr([x["nt"] for x in sm if x["auc"] == x["auc"]], [x["auc"] for x in sm if x["auc"] == x["auc"]]).correlation
        say(f"- H9 softmax exclusion AUC vs number of answers of the negated atom: Spearman {rho:+.3f} â†’ {'held' if rho < -0.1 else 'FAILED'}")
        d10 = np.nanmean([x["auc"] for x in q2]) - np.nanmean([x["auc"] for x in sm])
        say(f"- H10 QTO-style minus softmax exclusion AUC â‰¥ 0.05: {np.nanmean([x['auc'] for x in q2]):.3f} vs "
            f"{np.nanmean([x['auc'] for x in sm]):.3f} ({d10:+.3f}) â†’ {'held' if d10 >= 0.05 else 'FAILED'}")

        say()
        say("## Test 2: rewriting 'not' using functional relations (2in, 3in)")
        say(f"Functional relations (â‰¥ 90% of entities with a predecessor have exactly one, training graph): {len(FUNC)} of 474")
        for lab, kidx in (("SN", "SN"), ("QTO-style", "QTO")):
            say()
            say(f"### normalisation: {lab}")
            say("| negated relation | queries | STD MRR | RW MRR | MAX MRR | STD excl. AUC | RW excl. AUC | MAX excl. AUC | "
                "STD hard excl. | RW hard excl. | MAX hard excl. |")
            say("|---|---|---|---|---|---|---|---|---|---|---|")
            res = {}
            for grp in ("functional", "non-functional"):
                rows = {v: [] for v in ("STD", "RW", "MAX")}
                for typ in ("2in", "3in"):
                    kind, k = ch[typ][kidx]
                    qsel = [q for q in test[typ] if (negated_atom(q, typ)[1] in FUNC) == (grp == "functional")]
                    for v, nf in (("STD", None), ("RW", neg_rw), ("MAX", neg_max)):
                        rows[v] += evaluate(SPLIT,typ, kind, k, negfun=nf, qs=qsel)
                res[grp] = rows
                say(f"| {grp} | {len(rows['STD'])} | {mean(rows['STD'], 'mrr'):.4f} | {mean(rows['RW'], 'mrr'):.4f} | {mean(rows['MAX'], 'mrr'):.4f} | "
                    f"{mean(rows['STD'], 'auc'):.3f} | {mean(rows['RW'], 'auc'):.3f} | {mean(rows['MAX'], 'auc'):.3f} | "
                    f"{mean(rows['STD'], 'hauc'):.3f} | {mean(rows['RW'], 'hauc'):.3f} | {mean(rows['MAX'], 'hauc'):.3f} |")
            f_, n_ = res["functional"], res["non-functional"]
            h11 = mean(f_["MAX"], "auc") >= mean(f_["STD"], "auc") + 0.02 and mean(f_["MAX"], "mrr") >= mean(f_["STD"], "mrr") - 0.005
            h12 = mean(f_["RW"], "auc") > mean(f_["STD"], "auc") and mean(f_["RW"], "mrr") < mean(f_["STD"], "mrr")
            h13 = mean(n_["MAX"], "auc") - mean(n_["STD"], "auc") < 0.02
            say()
            say(f"- H11 ({lab}) functional: MAX â‰¥ STD + 0.02 excl. AUC and MRR â‰¥ STD âˆ’ 0.005 â†’ {'held' if h11 else 'FAILED'}")
            say(f"- H12 ({lab}) functional: RW better excl. AUC but worse MRR than STD â†’ {'held' if h12 else 'FAILED'}")
            say(f"- H13 ({lab}) non-functional: MAX gain < 0.02 excl. AUC â†’ {'held' if h13 else 'FAILED'}")
        if SPLIT == "test":
            (HERE / f"kg_neg_results{TAG}.md").write_text("\n".join(OUT) + "\n", encoding="utf-8")
