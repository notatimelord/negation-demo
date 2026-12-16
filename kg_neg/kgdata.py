"""Dataset-dependent pieces for experiments F-J (dataset from env KG_DS, as cqd_neg.py).
Graphs per split, score bases (incl. faithful QTO and CKGC-lite), CAL-RN (fitted as in calib_kg.py, cached to disk)."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import cqd_neg as C
from safe_data import DS, NR_DS, TAG, triples

HERE = Path(__file__).resolve().parent
NE = C.NE
TRAIN, VALID, TEST = C.train, triples("valid"), triples("test")


def graph(trips):
    g = defaultdict(set)
    for h, r, t in trips:
        g[(h, r)].add(t)
    return g


G_TRAIN, G_TV, G_FULL = C.tails_train, graph(TRAIN + VALID), C.tails_full
REF = {"valid": G_TV, "test": G_FULL}        # graph that defines the answers of a split's queries
PREV = {"valid": G_TRAIN, "test": G_TV}      # graph that defines the easy answers
KNOWN = {"valid": G_TRAIN, "test": G_TV}     # observed edges when answering a split's queries (CKGC convention)
NT = C.NT                                    # number of training tails per (head, relation)
QTO_HP = {"FB15k-237-betae": {"thr": 0.0002, "neg_scale": 3}, "NELL-betae": {"thr": 0.0002, "neg_scale": 6}}[DS]
CKGC_EPS = {"FB15k-237-betae": 5e-5, "NELL-betae": 1e-5}[DS]

# ------------------------------------------------------------------ CAL-RN (identical procedure and seeds to calib_kg.py / select_kg.py)
K_CAL, NSAMP, BATCH, LAMS = 50, 200, 200, [1.0, 10.0, 100.0]
_vrows = sorted({(h, r) for h, r, t in VALID})
_perm = np.random.default_rng(31).permutation(len(_vrows))
CAL_ROWS = [_vrows[i] for i in _perm[: len(_vrows) // 2]]
HELD_ROWS = [_vrows[i] for i in _perm[len(_vrows) // 2:]]
CALSET = set(CAL_ROWS)


def _fit_calrn(fit_rows=None):
    fit_rows = CAL_ROWS if fit_rows is None else fit_rows
    lab = graph(TRAIN + VALID)
    srng = np.random.default_rng(37)
    Z, Y, Wt, Rl, Nt, G = [], [], [], [], [], []
    for i in range(0, len(fit_rows), BATCH):
        part = fit_rows[i:i + BATCH]
        z = torch.log_softmax(C.raw(torch.tensor([a for a, _ in part]), torch.tensor([b for _, b in part])), 1)
        top = torch.topk(z, K_CAL, dim=1).indices.numpy()
        zn = z.numpy()
        for j, (a, b) in enumerate(part):
            pos = lab[(a, b)]
            tk = set(top[j].tolist())
            idx = list(tk | pos)
            neg_out = NE - len(tk | pos)
            cand = srng.integers(0, NE, NSAMP + 60)
            cand = [c for c in dict.fromkeys(cand.tolist()) if c not in tk and c not in pos][:NSAMP]
            w = [1.0] * len(idx) + [neg_out / max(1, len(cand))] * len(cand)
            idx = idx + cand
            Z.append(zn[j, idx]); Y.append(np.array([1.0 if e in pos else 0.0 for e in idx])); Wt.append(np.array(w))
            Rl.append(np.full(len(idx), b)); Nt.append(np.full(len(idx), np.log1p(NT.get((a, b), 0)))); G.append(np.full(len(idx), i + j))
    z, y, w, rl, nt, g = [np.concatenate(v) for v in (Z, Y, Wt, Rl, Nt, G)]

    def logits(P, z, rl, nt):
        return torch.nn.functional.softplus(P[0] + P[4:4 + NR_DS][rl]) * z + P[1] + P[4 + NR_DS:][rl] + P[2] * nt

    def fit(m, lam):
        zz, yy, ww, nn = (torch.tensor(v[m], dtype=torch.float64) for v in (z, y, w, nt))
        rr = torch.tensor(rl[m], dtype=torch.long)
        P = torch.zeros(4 + 2 * NR_DS, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([P], max_iter=300, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            with torch.enable_grad():
                l = (ww * torch.nn.functional.binary_cross_entropy_with_logits(logits(P, zz, rr, nn), yy, reduction="none")).sum()
                l = l + lam * (P[4:] ** 2).sum()
                l.backward()
            return l
        with torch.enable_grad():
            opt.step(closure)
        return P.detach()

    inner = np.random.default_rng(41).random(len(fit_rows)) < 0.8
    tr, ho = inner[g], ~inner[g]
    best = None
    for lam in LAMS:
        P = fit(tr, lam)
        zz, yy, ww, nn = (torch.tensor(v[ho], dtype=torch.float64) for v in (z, y, w, nt))
        lo = float((ww * torch.nn.functional.binary_cross_entropy_with_logits(
            logits(P, zz, torch.tensor(rl[ho], dtype=torch.long), nn), yy, reduction="none")).sum() / ww.sum())
        if best is None or lo < best[1]:
            best = (lam, lo)
    return fit(np.ones(len(z), dtype=bool), best[0]), best[0]


_cache = HERE / f"calrn_params{TAG or '_fb'}.pt"
if _cache.exists():
    PRN, RIDGE = torch.load(_cache).values()
else:
    PRN, RIDGE = _fit_calrn()
    torch.save({"P": PRN, "ridge": RIDGE}, _cache)


def refit_calrn(exclude_rows, name):
    """Refit CAL-RN on all validation rows except `exclude_rows` (cached as calrn_params_{name}.pt) and make it the active one."""
    global PRN, RIDGE
    path = HERE / f"calrn_params_{name}.pt"
    fit_rows = [r for r in _vrows if r not in set(exclude_rows)]
    if path.exists():
        st = torch.load(path)
        PRN, RIDGE = st["P"], st["ridge"]
    else:
        PRN, RIDGE = _fit_calrn(fit_rows)
        torch.save({"P": PRN, "ridge": RIDGE, "n_fit_rows": len(fit_rows)}, path)
    return len(fit_rows)


# ------------------------------------------------------------------ score bases
def base(x, name, h, r, split):
    """x raw scores [n, NE]; returns scores in [0, 1]."""
    if name == "softmax":
        return torch.softmax(x, 1)
    if name == "sigmoid":
        return torch.sigmoid(x)
    if name == "minmax":
        lo, hi = x.min(1, keepdim=True).values, x.max(1, keepdim=True).values
        return (x - lo) / (hi - lo + 1e-9)
    hr = list(zip(h.tolist(), r.tolist()))
    if name == "qtostyle":  # what 15m-15q called "QTO-style": softmax x max(1, NT), capped at 1
        n = torch.tensor([max(1, NT.get(k, 0)) for k in hr], dtype=x.dtype)
        return (torch.softmax(x, 1) * n[:, None]).clamp(max=1.0)
    if name in ("qto", "qto_nok", "qto_common"):  # faithful QTO (bys0318/QTO model.py): threshold, cap 0.9999, training edges = 1
        n = torch.tensor([max(1, NT.get(k, 0)) for k in hr], dtype=x.dtype)
        p = torch.softmax(x, 1) * n[:, None]
        p = p * (p >= QTO_HP["thr"])
        p = torch.where(p >= 1, torch.full_like(p, 0.9999), p)
        if name == "qto_nok":
            return p
        # native QTO sets only TRAINING edges to 1; "qto_common" uses the common observed graph of the split (train + valid for test)
        return _set_known(p, hr, G_TRAIN if name == "qto" else KNOWN[split])
    if name in ("ckgc", "ckgc_nok"):  # CKGC without its learned scale (changyi7231/CKGC main.py test()): alpha 0.1, clamp, epsilon, known = 1
        n = torch.tensor([NT.get(k, 0) or 0.1 for k in hr], dtype=x.dtype)
        p = (torch.softmax(x, 1) * n[:, None]).clamp(max=1.0)
        p = p.masked_fill(p <= CKGC_EPS, 0.0)
        return _set_known(p, hr, KNOWN[split]) if name == "ckgc" else p
    if name in ("calrn", "calrn_k"):
        zz = torch.log_softmax(x, 1).double()
        rr = r.long()
        lg = torch.nn.functional.softplus(PRN[0] + PRN[4:4 + NR_DS][rr])[:, None] * zz + (PRN[1] + PRN[4 + NR_DS:][rr])[:, None]
        lg = lg + PRN[2] * torch.tensor([np.log1p(NT.get(k, 0)) for k in hr], dtype=torch.float64)[:, None]
        p = torch.sigmoid(lg).float()
        return _set_known(p, hr, KNOWN[split]) if name == "calrn_k" else p
    raise ValueError(name)


def _set_known(p, hr, g):
    p = p.clone()
    for j, k in enumerate(hr):
        kn = g.get(k)
        if kn:
            p[j, list(kn)] = 1.0
    return p


def known_one(p, hr, split):
    return _set_known(p, hr, KNOWN[split])


def atom_fn(name, split, known=False):
    """atom function for kgq.cqd_score; known=True additionally sets observed edges to 1."""
    def atom(heads, rels):
        h, r = torch.as_tensor(heads), torch.as_tensor(rels)
        p = base(C.raw(h, r), name, h, r, split)
        return _set_known(p, list(zip(h.tolist(), r.tolist())), KNOWN[split]) if known else p
    return atom


def queries(split, typ):
    return C.by_type(split)[typ]


def answers(split):
    return C.answers(split)
