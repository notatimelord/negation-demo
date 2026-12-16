"""Pure query logic (no data loading), used by the audit and by experiments F-J.
- exact(): exact answers of BetaE negation/positive structures on a set-valued graph {(head, rel): set(tails)}
- cqd_score(): CQD-Beam scores with separate atom functions for positive and negated sub-expressions
- negations, tie-aware ranking metrics, exclusion AUC."""
import numpy as np
import torch

TYPES = ["2in", "3in", "inp", "pin", "pni"]


# ------------------------------------------------------------------ exact answers on a graph
def proj(S, r, g):
    out = set()
    for e in S:
        out |= g.get((e, r), set())
    return out


def exact(q, typ, g, NE):
    """answers of query q on graph g. Negation = complement within the NE entities."""
    if typ == "2in":
        (a1, (r1,)), (a2, (r2, _)) = q
        return proj({a1}, r1, g) - proj({a2}, r2, g)
    if typ == "3in":
        (a1, (r1,)), (a2, (r2,)), (a3, (r3, _)) = q
        return (proj({a1}, r1, g) & proj({a2}, r2, g)) - proj({a3}, r3, g)
    if typ == "inp":
        ((a1, (r1,)), (a2, (r2, _))), (r3,) = q
        return proj(proj({a1}, r1, g) - proj({a2}, r2, g), r3, g)
    if typ == "pin":
        (a1, (r1, r2)), (a3, (r3, _)) = q
        return proj(proj({a1}, r1, g), r2, g) - proj({a3}, r3, g)
    if typ == "pni":
        (a1, (r1, r2, _)), (a3, (r3,)) = q
        return proj({a3}, r3, g) - proj(proj({a1}, r1, g), r2, g)
    raise ValueError(typ)


def positive_only(q, typ, g):
    """answers of the query with the negated sub-expression removed ('A' of 'A and not B')."""
    if typ == "2in":
        (a1, (r1,)), _ = q
        return proj({a1}, r1, g)
    if typ == "3in":
        (a1, (r1,)), (a2, (r2,)), _ = q
        return proj({a1}, r1, g) & proj({a2}, r2, g)
    if typ == "inp":
        ((a1, (r1,)), _), (r3,) = q
        return proj(proj({a1}, r1, g), r3, g)
    if typ == "pin":
        (a1, (r1, r2)), _ = q
        return proj(proj({a1}, r1, g), r2, g)
    if typ == "pni":
        _, (a3, (r3,)) = q
        return proj({a3}, r3, g)
    raise ValueError(typ)


def split_answers(q, typ, prev, ref, NE):
    """BetaE-style answer split: hard = new in ref, easy = answers in both, invalidated = answers in prev only."""
    a_ref, a_prev = exact(q, typ, ref, NE), exact(q, typ, prev, NE)
    return a_ref - a_prev, a_ref & a_prev, a_prev - a_ref


# ------------------------------------------------------------------ negations
def make_neg(name, qto_scale=1.0):
    if name == "std":
        return lambda p: 1 - p
    if name == "qto":  # QTO: 1 - min(1, neg_scale * p)
        return lambda p: 1 - (qto_scale * p).clamp(max=1.0)
    if name.startswith("sugeno"):
        lam = float(name[6:])
        return lambda p: (1 - p) / (1 + lam * p)
    if name.startswith("yager"):
        w = float(name[5:])
        return lambda p: (1 - p.clamp(0, 1) ** w).clamp(min=0) ** (1 / w)
    raise ValueError(name)


# ------------------------------------------------------------------ CQD-Beam scoring
def cqd_score(q, typ, atom_pos, atom_neg, neg, k, drop_neg=False):
    """atom_*(heads list, rels list) -> tensor [n, NE] in [0, 1]. atom_neg is used for every atom inside the negated
    sub-expression; neg maps a score vector to its negation. drop_neg=True scores the positive-only query."""
    def project(s, r, atom):
        v = torch.topk(s, min(k, s.numel()))
        return (v.values[:, None] * atom(v.indices.tolist(), [r] * len(v.indices))).max(0).values

    if typ == "2in":
        (a1, (r1,)), (a2, (r2, _)) = q
        s = atom_pos([a1], [r1])[0]
        return s if drop_neg else s * neg(atom_neg([a2], [r2])[0])
    if typ == "3in":
        (a1, (r1,)), (a2, (r2,)), (a3, (r3, _)) = q
        s = atom_pos([a1, a2], [r1, r2]).prod(0)
        return s if drop_neg else s * neg(atom_neg([a3], [r3])[0])
    if typ == "inp":
        ((a1, (r1,)), (a2, (r2, _))), (r3,) = q
        s = atom_pos([a1], [r1])[0]
        if not drop_neg:
            s = s * neg(atom_neg([a2], [r2])[0])
        return project(s, r3, atom_pos)
    if typ == "pin":
        (a1, (r1, r2)), (a3, (r3, _)) = q
        c = project(atom_pos([a1], [r1])[0], r2, atom_pos)
        return c if drop_neg else c * neg(atom_neg([a3], [r3])[0])
    if typ == "pni":
        (a1, (r1, r2, _)), (a3, (r3,)) = q
        s = atom_pos([a3], [r3])[0]
        return s if drop_neg else s * neg(project(atom_neg([a1], [r1])[0], r2, atom_neg))
    raise ValueError(typ)


POS_TYPES = ["1p", "2p", "2i", "3i"]


def exact_pos(q, typ, g):
    if typ == "1p":
        a, (r,) = q
        return proj({a}, r, g)
    if typ == "2p":
        a, (r1, r2) = q
        return proj(proj({a}, r1, g), r2, g)
    if typ == "2i":
        return proj({q[0][0]}, q[0][1][0], g) & proj({q[1][0]}, q[1][1][0], g)
    if typ == "3i":
        return proj({q[0][0]}, q[0][1][0], g) & proj({q[1][0]}, q[1][1][0], g) & proj({q[2][0]}, q[2][1][0], g)
    raise ValueError(typ)


def cqd_score_pos(q, typ, atom, k):
    if typ == "1p":
        a, (r,) = q
        return atom([a], [r])[0]
    if typ == "2p":
        a, (r1, r2) = q
        s = atom([a], [r1])[0]
        v = torch.topk(s, min(k, s.numel()))
        return (v.values[:, None] * atom(v.indices.tolist(), [r2] * len(v.indices))).max(0).values
    if typ in ("2i", "3i"):
        return atom([e for e, _ in q], [rr[0] for _, rr in q]).prod(0)
    raise ValueError(typ)


def topk_rates(s, exclude, forbidden, positive, K=10):
    """over the ranking with `exclude` removed: share of the top K in `forbidden`, and share not in `positive`."""
    s = s.clone().double()
    if exclude:
        s[list(exclude)] = -np.inf
    top = torch.topk(s, K).indices.tolist()
    return sum(t in forbidden for t in top) / K, sum(t not in positive for t in top) / K


# ------------------------------------------------------------------ metrics
def rank_stats(s, hard, easy, ks=(1, 3, 10)):
    """filtered ranks of the hard answers; ties with non-answers broken uniformly at random.
    Returns dict with mrr (expected rank), mrr_opt (ties favourable), mrr_pess, hits@k (exact probability), tie_share."""
    if not hard:
        return None
    s = s.double().clone()
    hl = list(hard)
    tgt = s[hl].clone()
    s[list(hard | easy)] = -np.inf
    gt = (s[None, :] > tgt[:, None]).sum(1).double()
    eq = (s[None, :] == tgt[:, None]).sum(1).double()
    exp_rank = 1 + gt + eq / 2
    out = {"mrr": float((1 / exp_rank).mean()), "mrr_opt": float((1 / (1 + gt)).mean()),
           "mrr_pess": float((1 / (1 + gt + eq)).mean()), "tie_share": float((eq > 0).double().mean())}
    # exact expected reciprocal rank under random tie-breaking: mean over u in 0..eq of 1/(1+gt+u)
    rr = (1.0 / (1 + gt)).numpy()
    for i in torch.nonzero(eq > 0).flatten().tolist():
        rr[i] = np.mean(1.0 / (1 + float(gt[i]) + np.arange(int(eq[i]) + 1)))
    out["mrr"] = float(np.mean(rr))
    for kk in ks:
        out[f"h{kk}"] = float(((kk - gt) / (eq + 1)).clamp(0, 1).mean())
    return out


def excl_auc(s, hard, X):
    """share of (hard answer, excluded entity) pairs with the answer above; ties count half."""
    if not X or not hard:
        return np.nan
    a = s[list(hard)].double().numpy()
    x = np.sort(s[list(X)].double().numpy())
    lo = np.searchsorted(x, a, side="left")
    hi = np.searchsorted(x, a, side="right")
    return float(((lo + 0.5 * (hi - lo)) / len(x)).mean())
