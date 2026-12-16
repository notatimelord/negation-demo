"""Safe loading of the BetaE pickles (downloaded data): only plain containers are allowed, no code."""
import collections
import os
import pickle
from pathlib import Path

DS = os.environ.get("KG_DS", "FB15k-237-betae")  # NELL-betae for the confirmation (confirm_link_prereg.md)
DATA = Path(__file__).resolve().parent.parent / "kg_data" / DS
_stats = dict(l.split(":") for l in open(DATA / "stats.txt") if ":" in l)
NE_DS, NR_DS = int(_stats["numentity"]), int(_stats["numrelations"])
TAG = "" if DS == "FB15k-237-betae" else "_" + DS.split("-")[0].lower()  # file-name suffix, empty for FB15k-237
ALLOWED = {("collections", "defaultdict"): collections.defaultdict, ("builtins", "set"): set,
           ("builtins", "frozenset"): frozenset, ("builtins", "tuple"): tuple, ("builtins", "list"): list,
           ("builtins", "dict"): dict, ("builtins", "str"): str, ("builtins", "int"): int}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return ALLOWED[(module, name)]
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def load(name, data=DATA):
    with open(data / name, "rb") as f:
        return SafeUnpickler(f).load()


def triples(split, data=DATA):
    return [tuple(map(int, l.split())) for l in open(data / f"{split}.txt") if l.strip()]


# BetaE query structures (Ren & Leskovec 2020); 'n' marks a negated atom
STRUCT = {
    ("e", ("r",)): "1p",
    ("e", ("r", "r")): "2p",
    (("e", ("r",)), ("e", ("r",))): "2i",
    (("e", ("r",)), ("e", ("r",)), ("e", ("r",))): "3i",
    (("e", ("r",)), ("e", ("r", "n"))): "2in",
    (("e", ("r",)), ("e", ("r",)), ("e", ("r", "n"))): "3in",
    ((("e", ("r",)), ("e", ("r", "n"))), ("r",)): "inp",
    (("e", ("r", "r")), ("e", ("r", "n"))): "pin",
    (("e", ("r", "r", "n")), ("e", ("r",))): "pni",
}
