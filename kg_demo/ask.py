"""Plain-English layer for the simple page: typed question -> query on NELL995, and a result a beginner can read.
The matching is local and rule-based (entity names + relation wording), no language model. The scoring is engine.explain_nell."""
import contextlib
import math
import re

import engine as E

# base relation -> (how to say ?x given the head, how to say ?x given the tail, extra words people might type)
L = {
    "teamplaysagainstteam": ("plays against {}", "plays against {}", "play against versus vs opponent team"),
    "clothingtogowithclothing": ("goes with {}", "goes with {}", "go with wear match clothes clothing"),
    "athleteplaysforteam": ("is a team {} plays for", "plays for {}", "play for player athlete team"),
    "athleteplayssport": ("is a sport {} plays", "plays {}", "play sport player athlete"),
    "athleteplaysinleague": ("is a league {} plays in", "plays in the {}", "play league player athlete"),
    "teamplaysinleague": ("is a league {} plays in", "plays in the {}", "play league team"),
    "teamplayssport": ("is a sport {} plays", "plays {}", "play sport team"),
    "teamplaysincity": ("is a city {} plays in", "plays in {}", "play city team"),
    "teamwontrophy": ("is a trophy {} won", "has won the {}", "won win trophy team"),
    "actorstarredinmovie": ("is a movie {} acted in", "acted in {}", "act actor star movie film"),
    "directordirectedmovie": ("is a movie {} directed", "directed {}", "direct director movie film"),
    "bookwriter": ("wrote {}", "is a book by {}", "wrote write writer author book"),
    "musicianplaysinstrument": ("is an instrument {} plays", "plays the {}", "play instrument musician"),
    "musicartistgenre": ("is a music style of {}", "plays {} music", "music genre style artist"),
    "citylocatedincountry": ("is the country {} is in", "is a city in {}", "city cities located country"),
    "citylocatedinstate": ("is the state {} is in", "is a city in {}", "city cities located state"),
    "statelocatedincountry": ("is the country {} is in", "is a state in {}", "state located country"),
    "locationlocatedwithinlocation": ("is a place that contains {}", "is a place inside {}", "place located inside within"),
    "atlocation": ("is a place where {} is found", "is found in {}", "found located place"),
    "citycapitalofcountry": ("is the country {} is the capital of", "is the capital of {}", "capital city"),
    "organizationheadquarteredincity": ("is a city where {} is based", "is based in {}", "based headquartered headquarters company city"),
    "organizationheadquarteredincountry": ("is a country where {} is based", "is based in {}", "based headquartered company country"),
    "hasofficeincity": ("is a city where {} has an office", "has an office in {}", "office company city"),
    "hasofficeincountry": ("is a country where {} has an office", "has an office in {}", "office company country"),
    "animaleatfood": ("is something {} eats", "eats {}", "eat eats food animal"),
    "animaleatvegetable": ("is a vegetable {} eats", "eats {}", "eat eats vegetable animal"),
    "animalpreyson": ("is hunted by {}", "hunts {}", "hunt prey eat animal"),
    "animaldevelopdisease": ("is a disease {} can get", "can get {}", "get disease sick animal"),
    "animalistypeofanimal": ("is a broader group that includes {}", "is a kind of {}", "kind type animal animals"),
    "animalthatfeedoninsect": ("is an insect {} eats", "eats {}", "eat feed insect"),
    "invertebratefeedonfood": ("is something {} feeds on", "feeds on {}", "eat feed insect"),
    "drugpossiblytreatsphysiologicalcondition": ("is a condition {} may treat", "may treat {}", "treat cure drug medicine"),
    "drughassideeffect": ("is a side effect of {}", "can cause {}", "side effect cause drug medicine"),
    "foodcancausedisease": ("is a disease {} can cause", "can cause {}", "cause disease food"),
    "fooddecreasestheriskofdisease": ("is a disease {} helps prevent", "helps prevent {}", "prevent reduce risk disease food"),
    "agriculturalproductcookedwithagriculturalproduct": ("is cooked with {}", "is cooked with {}", "cook cooked food"),
    "agriculturalproductcutintogeometricshape": ("is a shape {} is cut into", "is cut into {}", "cut shape food"),
    "agriculturalproductcontainchemical": ("is something {} contains", "contains {}", "contain food chemical"),
    "agriculturalproductcomingfromvertebrate": ("is an animal {} comes from", "comes from {}", "come from animal food"),
    "agriculturalproductincludingagriculturalproduct": ("is a kind of {}", "is a group that includes {}", "kind include food"),
    "bakedgoodservedwithbeverage": ("is a drink served with {}", "is served with {}", "serve served drink baked"),
    "fishservedwithfood": ("is served with {}", "is served with {}", "serve served fish food"),
    "beveragemadefrombeverage": ("is used to make {}", "is made from {}", "made drink beverage"),
    "clothingmadefromplant": ("is a plant {} is made from", "is made from {}", "made clothes plant"),
    "itemfoundinroom": ("is a room where you find {}", "is found in the {}", "find found room item"),
    "furniturefoundinroom": ("is a room where you find {}", "is furniture found in the {}", "find found room furniture"),
    "sportusesequipment": ("is equipment used in {}", "is a sport that uses a {}", "use used equipment sport"),
    "sportusesstadium": ("is a stadium used for {}", "is a sport played at {}", "stadium sport"),
    "stadiumlocatedincity": ("is the city {} is in", "is a stadium in {}", "stadium city"),
    "personborninlocation": ("is a place {} was born", "was born in {}", "born person people"),
    "personbornincity": ("is the city {} was born in", "was born in {}", "born person people city"),
    "persondiedincountry": ("is the country {} died in", "died in {}", "died die person people"),
    "persongraduatedfromuniversity": ("is a university {} graduated from", "graduated from {}", "graduate studied university"),
    "persongraduatedschool": ("is a school {} graduated from", "graduated from {}", "graduate studied school"),
    "ceoof": ("is a company {} runs", "is the CEO of {}", "ceo boss run company"),
    "worksfor": ("is where {} works", "works for {}", "work works employee"),
    "personleadsorganization": ("is an organization {} leads", "leads {}", "lead leads head organization"),
    "personbelongstoorganization": ("is an organization {} belongs to", "belongs to {}", "belong member organization"),
    "topmemberoforganization": ("is an organization {} is a top member of", "is a top member of {}", "member organization"),
    "companyeconomicsector": ("is an industry {} is in", "is a company in {}", "industry sector company companies"),
    "producesproduct": ("is made by {}", "makes {}", "make makes produce product"),
    "automakerproducesmodel": ("is a car made by {}", "makes the {}", "car make model"),
    "acquired": ("was bought by {}", "bought {}", "buy bought acquired own"),
    "competeswith": ("competes with {}", "competes with {}", "compete competitor rival"),
    "agentcompeteswithagent": ("competes with {}", "competes with {}", "compete competitor rival"),
    "agentcollaborateswithagent": ("works with {}", "works with {}", "work with collaborate partner"),
    "agentcreated": ("was created by {}", "created {}", "create created made"),
    "agentcontrols": ("is controlled by {}", "controls {}", "control own"),
    "televisionstationaffiliatedwith": ("is a network {} belongs to", "is a TV station of {}", "tv television station channel network"),
    "televisionstationincity": ("is the city {} is in", "is a TV station in {}", "tv television station city"),
    "languageofcountry": ("is a country that speaks {}", "is a language spoken in {}", "language speak spoken country"),
    "countrycurrency": ("is the money used in {}", "is a country that uses the {}", "money currency country"),
    "subpartof": ("is something {} is part of", "is part of {}", "part"),
    "subpartoforganization": ("is something {} is part of", "is part of {}", "part organization"),
    "proxyfor": ("is linked to {}", "is linked to {}", "proxy linked"),
    "mutualproxyfor": ("is linked to {}", "is linked to {}", "proxy linked"),
    "synonymfor": ("is another name for {}", "is another name for {}", "synonym name called"),
    "chemicalistypeofchemical": ("is a broader group that includes {}", "is a kind of {}", "kind type chemical"),
    "professionistypeofprofession": ("is a broader job that includes {}", "is a kind of {}", "kind type job profession"),
    "plantincludeplant": ("is a kind of {}", "is a group that includes {}", "kind plant include"),
    "weaponssuchasweapons": ("is a kind of {}", "is a group that includes {}", "kind weapon"),
    "weaponmadeincountry": ("is a country that makes {}", "is a weapon made in {}", "weapon made country"),
    "haswife": ("is the wife of {}", "is the husband of {}", "wife married"),
    "hashusband": ("is the husband of {}", "is the wife of {}", "husband married"),
    "hasspouse": ("is married to {}", "is married to {}", "married spouse"),
    "hassibling": ("is a brother or sister of {}", "is a brother or sister of {}", "brother sister sibling"),
    "parentofperson": ("is a child of {}", "is a parent of {}", "parent child"),
    "fatherofperson": ("is a child of {}", "is the father of {}", "father child"),
    "motherofperson": ("is a child of {}", "is the mother of {}", "mother child"),
    "agentparticipatedinevent": ("is an event {} took part in", "took part in {}", "event participate"),
    "agentactsinlocation": ("is a place where {} is active", "is active in {}", "active place"),
    "agentbelongstoorganization": ("is an organization {} belongs to", "belongs to {}", "belong member organization"),
    "organizationhiredperson": ("was hired by {}", "hired {}", "hire hired"),
    "atdate": ("is a date for {}", "happened in {}", "date year when"),
    "thinghascolor": ("is the color of {}", "is {}", "color colour"),
    "thinghasshape": ("is the shape of {}", "is shaped like {}", "shape"),
    "lakeinstate": ("is the state {} is in", "is a lake in {}", "lake state"),
    "mountaininstate": ("is the state {} is in", "is a mountain in {}", "mountain state"),
    "cityliesonriver": ("is a river through {}", "is a city on the {}", "river city"),
    "airportincity": ("is the city {} is in", "is an airport in {}", "airport city"),
    "parkincity": ("is the city {} is in", "is a park in {}", "park city"),
    "museumincity": ("is the city {} is in", "is a museum in {}", "museum city"),
    "hotelincity": ("is the city {} is in", "is a hotel in {}", "hotel city"),
    "buildinglocatedincity": ("is the city {} is in", "is a building in {}", "building city"),
    "newspaperincity": ("is the city {} is in", "is a newspaper in {}", "newspaper city"),
    "radiostationincity": ("is the city {} is in", "is a radio station in {}", "radio station city"),
    "attractionofcity": ("is a city where {} is", "is an attraction in {}", "attraction city visit"),
    "stateorprovinceisborderedbystateorprovince": ("borders {}", "borders {}", "border next neighbour state"),
    "statehascapital": ("is the capital of {}", "has {} as its capital", "capital state"),
    "politicianholdsoffice": ("is a job {} holds", "holds the job of {}", "politician office"),
    "journalistwritesforpublication": ("is a publication {} writes for", "writes for {}", "journalist write newspaper"),
    "athletehomestadium": ("is the home stadium of {}", "plays home games at {}", "stadium athlete home"),
    "teamhomestadium": ("is the home stadium of {}", "plays home games at {}", "stadium team home"),
    "coachesteam": ("is a team {} coaches", "coaches the {}", "coach team"),
}

FALLBACK_WORDS = {}


def phrase(r, ename):
    raw = str(E.ID2REL[r]).replace("concept:", "")
    rev = raw.endswith("_reverse")
    base = raw.replace("_reverse", "")
    if base in L:
        return L[base][1 if rev else 0].format(ename)
    return f"is connected to {ename} (“{base}”{', backwards' if rev else ''})"


def short(e):
    name = E.ENT_NAMES[e]
    words = name.split("_")
    return " ".join(words[1:]) if len(words) > 1 else name


def atom(h, r):
    return {"e": int(h), "name": short(h), "r": int(r), "text": phrase(r, short(h))}


# ------------------------------------------------------------------ reading a typed question
STOP = set("""a an the what which who whom whose where when how is are was were be been being do does did can could would
should will that this these those it its they them their there here me my i you your we our of in on at to from by with
and or but not no also too any all some every everything anything something things thing ones one find show give list tell
except excluding without dont doesnt isnt arent wont cant""".split())


def stem(w):
    for suf in ("ies", "ing", "es", "ed", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def words_of(text):
    text = text.lower().replace("'s", "").replace("’s", "").replace("'", "").replace("’", "")
    return re.findall(r"[a-z0-9]+", text)


REL_WORDS = {}
VOCAB = set()
for r_ in range(len(E.ID2REL)):
    base_ = str(E.ID2REL[r_]).replace("concept:", "").replace("_reverse", "")
    if base_ in L:
        f_, b_, extra = L[base_]
        ws = {stem(w) for w in words_of(f_ + " " + b_ + " " + extra) if w not in STOP}
        REL_WORDS[r_] = (ws, base_)
        VOCAB |= ws
    else:
        REL_WORDS[r_] = (set(), base_)

INDEX = {}  # words of an entity name (without its category) -> [(entity, 1 if full name else 0)]
for i_, n_ in enumerate(E.ENT_NAMES):
    if i_ not in E.OUT_RELS:
        continue
    ws = words_of(n_.replace("_", " "))
    body = ws[1:] if len(ws) > 1 else ws
    if not body or len(body) > 6:
        continue
    INDEX.setdefault(tuple(body), []).append((i_, 1))
    if len(body) > 1 and len(body[-1]) > 3:
        INDEX.setdefault((body[-1],), []).append((i_, 0))


def variants(span):
    last = span[-1]
    out = {span, span[:-1] + (last + "s",), span[:-1] + (stem(last),)}
    if last.endswith("s"):
        out.add(span[:-1] + (last[:-1],))
    return out


def edges(e):
    return dict(E.OUT_RELS.get(e, []))


def read_part(text, prefer=None, category=None):
    """best (entity, relation) for one half of the question, or None."""
    ws = words_of(text)
    stems = {stem(w) for w in ws}
    best, best_score, best_span = None, -1e9, None
    for i in range(len(ws)):
        for j in range(i + 1, min(len(ws), i + 6) + 1):
            span = tuple(ws[i:j])
            if all(w in STOP for w in span):
                continue
            seen = {}
            for v in variants(span):
                for e, full in INDEX.get(v, []):
                    val = full + (0.75 if v == span else 0)
                    if category is not None and E.ENT_NAMES[e].split("_")[0] == category:
                        val += 1.5
                    seen[e] = max(seen.get(e, 0), val)
            if not seen:
                continue
            span_score = 6 * len(span) + 2.5 * (j / len(ws))
            if len(span) == 1 and stem(span[0]) in VOCAB:
                span_score -= 7  # "play", "city", "food": probably describing the relation, not naming the thing
            rest = stems - {stem(w) for w in span}
            after = {stem(w) for w in ws[j:]}
            have = None
            for e, full in seen.items():
                have = edges(e)
                if prefer is not None and not (rest & VOCAB):
                    have = {**have, prefer[0]: have.get(prefer[0], 0)}  # "but not shirts": same relation as the first half
                for r, n in have.items():
                    rw, base = REL_WORDS[r]
                    hit = len(rw & rest)
                    reverse = str(E.ID2REL[r]).endswith("_reverse")
                    order = 0 if not hit else (2 if bool(rw & after) != reverse else 0)  # "what do cows eat" vs "what eats cows"
                    s = span_score + 2 * full + 4 * min(hit, 3) + 0.6 * math.log1p(n) + (0.5 if rw else -3) + order
                    if prefer is not None:
                        pr, pbase = prefer
                        s += 5 if r == pr else (2.5 if base == pbase else 0)
                    if s > best_score:
                        best, best_score, best_span = (e, r), s, span
    if best and len(best_span) == 1 and stem(best_span[0]) in VOCAB:
        if any(w not in STOP and w != "for" and stem(w) not in VOCAB for w in ws):
            return None  # only matched a word like "goes", and the actual name is unknown
    return best


SPLIT = re.compile(r"\b(?:but\s+(?:are|is|do|does|did|was|were)?\s*(?:not|n't)|but\s+(?:aren'?t|isn'?t|don'?t|doesn'?t)|"
                   r"and\s+(?:are|is|do|does)?\s*not|except(?:\s+for)?|excluding|without|but\s+no)\b|\bnot\b", re.I)


def parse(question):
    q = question.strip().replace("’", "'")
    if not q:
        raise ValueError("Type a question first.")
    m = SPLIT.search(q)
    if not m:
        raise ValueError("I need a “but not” in the question. For example: What goes with boots but not with shirts?")
    left, right = q[: m.start()], q[m.end():]
    p = read_part(left)
    if p is None:
        raise ValueError(f"I don't know anything called that in “{left.strip()}”. This dataset is limited: try one of the examples below and change a word.")
    n = read_part(right, prefer=(p[1], REL_WORDS[p[1]][1]), category=E.ENT_NAMES[p[0]].split("_")[0])
    if n is None:
        raise ValueError(f"I understood the first part, but I don't know anything called “{right.strip(' ?.!')}”. Try another word after “but not”.")
    return {"pos": [atom(*p)], "neg": atom(*n)}


def options(e):
    return [{"r": r, "text": phrase(r, short(e)), "n": n} for r, n in sorted(edges(e).items(), key=lambda x: -x[1])]


def find(text):
    return [{"e": h["id"], "name": short(h["id"]), "kind": h["name"].split("_")[0]} for h in E.search_entities(text, 15)
            if h["id"] in E.OUT_RELS]


def surprise():
    for _ in range(400):
        q = E.random_testable()
        atoms_ = q["pos"] + [q["neg"]]
        if all(REL_WORDS[a["r"]][0] and REL_WORDS[a["r"]][1] not in ("proxyfor", "mutualproxyfor", "atdate", "subpartof") for a in atoms_):
            break
    return {"pos": [atom(a["e"], a["r"]) for a in q["pos"]], "neg": atom(q["neg"]["e"], q["neg"]["r"])}


# ------------------------------------------------------------------ seeing and hiding facts
# A fact is stored once, in its forward direction (even relation id); r + 1 is the same fact read backwards.
KIND = {}  # (h, r, t) -> studied (train: visible, the model learned from it) | unseen (valid: visible, not learned from) | hidden (test)
for kind_, triples_ in (("studied", E.D.TRAIN), ("unseen", E.D.VALID), ("hidden", E.D.TEST)):
    for h_, r_, t_ in triples_:
        KIND.setdefault((h_, r_, t_) if r_ % 2 == 0 else (t_, r_ - 1, h_), kind_)
BY_ENT = {}
for f_ in KIND:
    for e_ in {f_[0], f_[2]}:
        BY_ENT.setdefault(e_, []).append(f_)


def fact_text(h, r, t):
    base = REL_WORDS[r][1]
    if base in L:
        return f"{short(h)} {phrase(r + 1, short(t))}"
    return f"{short(h)} is connected to {short(t)} (“{base}”)"


def group_label(e, r, out):
    base, a, b = REL_WORDS[r][1], (short(e), "…") if out else ("…", short(e)), None
    if base in L:
        return f"{a[0]} {L[base][1].format(a[1])}"
    return f"{a[0]} is connected to {a[1]} (“{base}”)"


def facts(e, text="", group=None):
    """Facts about e, one group (relation + direction) at a time. Group id: '<relation>o' = e is the subject, '<relation>i' = e is the object."""
    groups = {}
    for h, r, t in BY_ENT.get(e, []):
        out = h == e
        g = groups.setdefault(f"{r}{'o' if out else 'i'}", {"label": group_label(e, r, out), "rows": []})
        g["rows"].append({"h": h, "r": r, "t": t, "id": int(t if out else h), "other": short(t if out else h),
                          "text": fact_text(h, r, t), "kind": KIND[h, r, t]})

    def free(g):
        return sum(x["kind"] != "studied" for x in g["rows"])

    order = sorted(groups, key=lambda k: (-free(groups[k]), -len(groups[k]["rows"]), k))
    if group not in groups:
        group = order[0] if order else None
    words = text.lower().split()
    rows = [x for x in (groups[group]["rows"] if group else []) if all(w in x["text"].lower() for w in words)]
    rows.sort(key=lambda x: (x["kind"] == "studied", x["kind"] != "hidden", x["other"].lower()))
    return {"name": short(e), "group": group, "rows": rows[:400],
            "groups": [{"id": k, "label": groups[k]["label"], "total": len(groups[k]["rows"]), "free": free(groups[k])} for k in order]}


@contextlib.contextmanager
def view(changes):
    """For the duration of one request, show (visible = true) or hide facts from the observed graph. The truth (E.REF) never changes.
    Callers hold E.LOCK."""
    saved = {}
    try:
        for h, r, t, visible in changes[:5000]:
            h, r, t = int(h), int(r), int(t)
            if (h, r, t) not in KIND:
                raise ValueError("That fact is not in the dataset.")
            if KIND[h, r, t] == "studied":
                raise ValueError("The AI learned that fact while training, so it can't be hidden.")
            for a, rel, b in ((h, r, t), (t, r + 1, h)):
                k = (a, rel)
                if k not in saved:
                    saved[k] = E.OBS.get(k)
                    E.OBS[k] = set(saved[k] or ())
                (E.OBS[k].add if visible else E.OBS[k].discard)(b)
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                E.OBS.pop(k, None)
            else:
                E.OBS[k] = v


# ------------------------------------------------------------------ answering
def sparql(pos, neg):
    """The query a normal database runs for (pos atoms, neg atom), with a plain-English comment on each line."""
    def pattern(e, r):
        name = ":" + re.sub(r"[^A-Za-z0-9_]+", "_", short(e)).strip("_")
        rel = ":" + REL_WORDS[r][1]
        return f"{name} {rel} ?x" if r % 2 == 0 else f"?x {rel} {name}"
    lines = [(f"  {pattern(e, r)} .", f"x {phrase(r, short(e))}") for e, r in pos]
    lines.append((f"  FILTER NOT EXISTS {{ {pattern(*neg)} }}", f"and it is NOT written down that x {phrase(neg[1], short(neg[0]))}"))
    return "\n".join(["SELECT ?x WHERE {"] + [f"  # {note}\n{code}" for code, note in lines] + ["}"])


def answer(pos, neg):
    d = E.explain_nell(pos, neg, 100.0, 3)
    for side in ("excluded", "answers"):
        for x in d[side]:
            x["name"] = short(x["id"])
    idx = {E.ENT_NAMES[i]: i for i in {x["id"] for x in d["excluded"] + d["answers"]}}
    for c in d["checked"]:
        c["name"] = short(idx[c["name"]]) if c["name"] in idx else " ".join(c["name"].split("_")[1:])
    m = {x["key"]: x for x in d["methods"]}
    if d["default"] and m["ecn"]["right"] < m["none"]["right"]:  # the fix loses on this question: open on a pair that shows it
        s0, s1 = m["none"]["scores"], m["ecn"]["scores"]
        d["default"] = next(([x["id"], y["id"]] for x in d["excluded"] for y in d["answers"]
                             if s0[y["id"]] > s0[x["id"]] and not s1[y["id"]] > s1[x["id"]]), d["default"])
    P = [(int(h), int(r)) for h, r in pos]
    N = (int(neg[0]), int(neg[1]))
    a = E.nell_atoms(P, "calrn", True).prod(0).double()
    b = E.nell_atoms([N], "calrn", True)[0].double()
    A_ref = set.intersection(*[set(E.REF.get(t, set())) for t in P])
    B_ref = set(E.REF.get(N, set()))
    d["top"] = [{"name": short(e), "label": "right" if e in A_ref and e not in B_ref else ("wrong" if e in A_ref else "unknown")}
                for e in E.torch.topk(a * (1 - b), 10).indices.tolist()]
    d["pos"] = [atom(*t) for t in P]
    d["neg"] = atom(*N)
    d["query"] = sparql(P, N)
    return d
