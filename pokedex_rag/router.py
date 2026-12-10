"""Rule-based query understanding: which Pokémon, types, regions, stats and intent a question is about.

Rules instead of an LLM call keep this fast, free and predictable, and they work the same
with a 3B local model as with a large hosted one.
"""

import re
from dataclasses import dataclass, field

from .store import REGIONS, mentioned_names, norm
from .typechart import TYPES

GEN_WORDS = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9}
GEN_REGION = {1: "kanto", 2: "johto", 3: "hoenn", 4: "sinnoh", 5: "unova", 6: "kalos", 7: "alola", 8: "galar", 9: "paldea"}

# Order matters: more specific phrases first.
STAT_PHRASES = [
    ("special attack", "spa"), ("sp atk", "spa"), ("spatk", "spa"), ("special defense", "spd"), ("sp def", "spd"),
    ("bulkiest", "bulk"), ("tankiest", "bulk"), ("bulk", "bulk"),
    ("fastest", "spe"), ("slowest", "spe"), ("speed", "spe"), ("quickest", "spe"),
    ("hp", "hp"), ("health", "hp"), ("attack", "atk"), ("defense", "def"), ("defence", "def"),
    ("base stat total", "bst"), ("bst", "bst"), ("strongest", "bst"), ("best stats", "bst"),
    ("highest stats", "bst"), ("weakest", "bst"), ("total stats", "bst"),
]
SUPERLATIVE = re.compile(r"\b(fastest|slowest|quickest|strongest|weakest|bulkiest|tankiest|highest|lowest|most|least|best|top|biggest|largest|rank)\b")
ASCENDING = re.compile(r"\b(slowest|weakest|lowest|least|worst)\b")

COUNTER = re.compile(r"\b(counter|counters|countering|beat|beats|beating|against|deal with|check|checks|handle|weak to|wall|walls|struggl\w*|lose to|losing to|answer to|stop)\b")
TEAM = re.compile(r"\b(team|teams|teammate|teammates|partner|partners|build|synergy|core|lineup|line up|party|squad|sixth|6th|fill|add to|rate my)\b")
MY_TEAM = re.compile(r"\b(my team|my party|my lineup|i have|i'm using|i am using|i use|my squad)\b")
MOVE_Q = re.compile(r"\bmoves?\b")
# "vs"/"compare" always mean a comparison; "better"/"faster" only when it isn't a counter question.
COMPARE = re.compile(r"\b(vs|versus|compare|compared|comparing|comparison|difference|differences|differ|head to head)\b")
COMPARE_WEAK = re.compile(r"\b(better|stronger|faster|slower|bulkier|tankier|who wins|who would win)\b")
EVOLVE = re.compile(r"\b(evolv\w*|evolution\w*|evo)\b")
TRADE = re.compile(r"\btrad(e|ed|es|ing)\b")
FRIENDSHIP = re.compile(r"\b(friendship|happiness|happy|affection)\b")
# A counter keyword right before a name: "counter to Garchomp", "better against Garchomp".
COUNTER_TAIL = re.compile(COUNTER.pattern + r"(?: to| for)?$")

# Filters: "which Pokémon learn X", "with Intimidate", "under 50 kg", "Speed over 100".
LEARN = re.compile(r"\b(learn|learns|learning|learned|learnt|know|knows|get|gets|use|uses|has|have|with)\b")
HAS = re.compile(r"\b(with|has|have|having|get|gets|got)\b")
LT = {"under": "<", "below": "<", "less than": "<", "fewer than": "<", "lighter than": "<", "shorter than": "<",
      "at most": "<=", "no more than": "<=", "not more than": "<=", "no heavier than": "<=", "no taller than": "<="}
GT = {"over": ">", "above": ">", "more than": ">", "greater than": ">", "heavier than": ">", "taller than": ">",
      "at least": ">=", "no less than": ">=", "not less than": ">=", "no lighter than": ">=", "no shorter than": ">="}
# CMP lists longer phrases first, and "no more than" starts before "more than", so negated forms win.
CMP = "|".join(map(re.escape, sorted({**LT, **GT}, key=len, reverse=True)))
UNITS = {"kg": ("weight_kg", 1), "kgs": ("weight_kg", 1), "kilo": ("weight_kg", 1), "kilos": ("weight_kg", 1),
         "kilogram": ("weight_kg", 1), "kilograms": ("weight_kg", 1),
         "lb": ("weight_kg", 0.45359237), "lbs": ("weight_kg", 0.45359237), "pound": ("weight_kg", 0.45359237),
         "pounds": ("weight_kg", 0.45359237),
         "m": ("height_m", 1), "meter": ("height_m", 1), "meters": ("height_m", 1), "metre": ("height_m", 1),
         "metres": ("height_m", 1), "cm": ("height_m", 0.01), "centimeters": ("height_m", 0.01),
         "centimetres": ("height_m", 0.01),
         "ft": ("height_m", 0.3048), "feet": ("height_m", 0.3048), "foot": ("height_m", 0.3048),
         "inch": ("height_m", 0.0254), "inches": ("height_m", 0.0254)}
SIZE = re.compile(rf"\b({CMP})\s+(\d+(?:\.\d+)?)\s*({'|'.join(sorted(UNITS, key=len, reverse=True))})\b")
STAT_WORDS = {"special attack": "spa", "sp atk": "spa", "spatk": "spa", "spa": "spa",
              "special defense": "spd", "special defence": "spd", "sp def": "spd", "spdef": "spd",
              "base stat total": "bst", "bst": "bst", "hp": "hp", "attack": "atk", "atk": "atk",
              "defense": "def", "defence": "def", "def": "def", "speed": "spe", "spe": "spe"}
STAT_ALT = "|".join(map(re.escape, sorted(STAT_WORDS, key=len, reverse=True)))
THRESHOLD = re.compile(rf"\b({STAT_ALT})\s+(?:stat\s+)?(?:of\s+)?({CMP})\s+(\d+)\b")
THRESHOLD_PRE = re.compile(rf"\b({CMP})\s+(\d+)\s+(?:base\s+)?({STAT_ALT})\b")


@dataclass
class Query:
    text: str
    pokemon: list = field(default_factory=list)      # resolved Pokémon names in order
    types: list = field(default_factory=list)
    region: str | None = None
    stat: str | None = None
    descending: bool = True
    intent: str = "lookup"                           # lookup | ranking | team | counter | compare | evolution | filter
    my_team: list = field(default_factory=list)
    opponents: list = field(default_factory=list)
    candidates: list = field(default_factory=list)   # "is Weavile or Mamoswine better vs Garchomp?"
    move: str | None = None                          # filter: Pokémon that can learn this move
    ability: str | None = None                       # filter: Pokémon that can have this ability
    numeric: list = field(default_factory=list)      # filter: (field, op, value), e.g. ("weight_kg", "<", 50)
    allow_legendary: bool = False
    allow_mega: bool = False
    about_moves: bool = False
    evo_item: str | None = None                      # evolution filters: "moon-stone", trade, friendship
    evo_trade: bool = False
    evo_friendship: bool = False


def or_candidates(dex, text):
    """Split "Is Weavile or Mamoswine better against Garchomp?" into (candidates, opponents).

    Candidates are a run of names joined by "or". Returns None when the question doesn't
    have that shape (e.g. "How do I counter Garchomp or Salamence?" names only opponents).
    """
    tokens = norm(text).split()
    spans = dex.find_spans(text)
    groups = []
    for span in spans:
        if groups and set(tokens[groups[-1][-1][2]:span[1]]) <= {"or", "and"}:
            groups[-1].append(span)
        else:
            groups.append([span])
    all_names = list(dict.fromkeys(n for n, _, _ in spans))
    for g in groups:
        joins = [t for a, b in zip(g, g[1:]) for t in tokens[a[2]:b[1]]]
        if "or" not in joins:
            continue
        names = list(dict.fromkeys(n for n, _, _ in g))
        rest = [n for n in all_names if n not in names]
        after_kw = COUNTER_TAIL.search(" " + " ".join(tokens[max(0, g[0][1] - 3):g[0][1]]))
        if rest and not after_kw:
            return names, rest
        if not rest and after_kw and len(names) >= 3:
            # "a better counter to Garchomp, Weavile or Mamoswine": the first name is the opponent.
            return names[1:], names[:1]
    return None


def parse_filters(dex, q, text, low):
    """Move/ability/size/stat conditions for "which Pokémon ..." questions."""
    if LEARN.search(low):
        q.move = next(iter(mentioned_names(dex.moves, low)), None)
    if HAS.search(low):
        q.ability = next((a for a in mentioned_names(dex.abilities, low)
                          if not q.move or dex.abilities[a]["display"] != dex.moves[q.move]["display"]), None)
    raw = text.lower().replace("sp. ", "sp ")
    for op, num, unit in SIZE.findall(raw):
        fld, scale = UNITS[unit]
        q.numeric.append((fld, LT.get(op) or GT[op], round(float(num) * scale, 2)))
    for stat, op, num in THRESHOLD.findall(raw):
        q.numeric.append((STAT_WORDS[stat], LT.get(op) or GT[op], int(num)))
    for op, num, stat in THRESHOLD_PRE.findall(raw):
        q.numeric.append((STAT_WORDS[stat], LT.get(op) or GT[op], int(num)))
    if q.move or q.ability:
        # "Fire Blast" names a move; it doesn't mean "Fire types".
        named = " ".join(norm(t["display"]) for t in [q.move and dex.moves[q.move], q.ability and dex.abilities[q.ability]] if t)
        q.types = [t for t in q.types if t not in named.split() or len(re.findall(rf"\b{t}\b", low)) > 1]
    return bool(q.move or q.ability or q.numeric)


GEN_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
                    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
                    "eighth": 8, "ninth": 9}
GEN_TOKEN = r"(\d|i{1,3}|iv|v|vi{0,3}|ix|" + "|".join(GEN_NUMBER_WORDS) + r")"
GEN_AFTER = re.compile(rf"\b(?:gen|generation) ?{GEN_TOKEN}\b")              # "gen 4", "gen iv", "generation four"
GEN_BEFORE = re.compile(rf"\b(\d)(?:st|nd|rd|th) (?:gen|generation)\b"         # "4th gen"
                        rf"|\b({'|'.join(GEN_NUMBER_WORDS)}) (?:gen|generation)\b")  # "fourth generation"


def mentioned_region(low):
    """First region named in normalized text, including adjectives: "Alolan", "Paldean", "Galarian", "Kalosian"."""
    for r in REGIONS:
        if re.search(rf"\b{r}(n|an|ian)?\b", low):
            return r
    return None


def gen_number(token):
    if token.isdigit():
        return int(token)
    return GEN_WORDS.get(token) or GEN_NUMBER_WORDS.get(token)


def gen_region(low):
    """Region for a generation mentioned in normalized text, e.g. "gen 4" / "4th gen" / "generation four" -> "sinnoh"."""
    m = GEN_AFTER.search(low)
    token = m.group(1) if m else None
    if token is None:
        m = GEN_BEFORE.search(low)
        token = (m.group(1) or m.group(2)) if m else None
    return GEN_REGION.get(gen_number(token)) if token else None


def parse(dex, text, history_pokemon=None):
    q = Query(text=text)
    low = " " + norm(text) + " "
    found = dex.find_in_text(text)
    q.pokemon = list(dict.fromkeys(n for n, _ in found))

    q.types = [t for t in TYPES if re.search(rf"\b{t}\b", low)]
    q.region = mentioned_region(low)
    if not q.region:
        q.region = gen_region(low)

    legend_no = re.search(r"\b(no|non|without|exclude|excluding|not) ?(legend|legendaries|legendary|ubers?)", low)
    q.allow_legendary = bool(re.search(r"\b(legend|legendary|legendaries|ubers?|mythical)\b", low)) and not legend_no
    q.allow_mega = bool(re.search(r"\bmegas?\b", low))
    q.about_moves = bool(MOVE_Q.search(low))

    is_counter = bool(COUNTER.search(low))
    is_team = bool(TEAM.search(low))
    has_filters = parse_filters(dex, q, text, low)
    is_compare = 2 <= len(q.pokemon) <= 4 and not MY_TEAM.search(low) and not is_team and (
        COMPARE.search(low) or (COMPARE_WEAK.search(low) and not is_counter))
    if is_compare:
        q.intent = "compare"
    elif EVOLVE.search(low) and not is_counter and not is_team:
        q.intent = "evolution"
        q.evo_item = next((item for key, item in dex.evo_items.items() if re.search(rf"\b{key}\b", low)), None)
        q.evo_trade = bool(TRADE.search(low))
        q.evo_friendship = bool(FRIENDSHIP.search(low))
        if not (q.pokemon or q.evo_item or q.evo_trade or q.evo_friendship):
            q.intent = "lookup"   # a general evolution question: let search handle it
    elif is_counter and q.pokemon:
        q.intent = "counter"
        cut = len(low[:COUNTER.search(low).start()].split())
        before = list(dict.fromkeys(n for n, pos in found if pos < cut))
        after = [n for n in dict.fromkeys(n for n, pos in found if pos >= cut) if n not in before]
        split = None if MY_TEAM.search(low) else or_candidates(dex, text)
        if split:
            q.candidates, q.opponents = split
        elif MY_TEAM.search(low) and before and after:
            # "My team is A, B, C. How do I beat X?": names before the counter keyword are mine.
            q.my_team, q.opponents = before, after
        elif MY_TEAM.search(low) and is_team and not before:
            # "Check my team: A, B, C" is a team review, not a counter request.
            q.intent, q.my_team = "team", q.pokemon
        else:
            q.opponents = q.pokemon
    elif is_team:
        q.intent = "team"
        q.my_team = q.pokemon
    elif has_filters and not q.pokemon:
        q.intent = "filter"
        sup = re.sub(r"\bat (least|most)\b", " ", low)
        if SUPERLATIVE.search(sup):
            # "fastest Pokémon that learn Trick Room": sort the matches by that stat.
            q.stat = next((stat for phrase, stat in STAT_PHRASES if re.search(rf"\b{phrase}\b", sup)), None)
            q.descending = not ASCENDING.search(sup)
        else:
            # "Speed over 100" lists by Speed; otherwise by base stat total.
            q.stat = next((f for f, _, _ in q.numeric if f not in ("weight_kg", "height_m")), None)
    elif SUPERLATIVE.search(low) and not q.pokemon:
        q.intent = "ranking"
        for phrase, stat in STAT_PHRASES:
            if re.search(rf"\b{phrase}\b", low):
                q.stat = stat
                break
        q.stat = q.stat or "bst"
        q.descending = not ASCENDING.search(low)

    # Follow-ups like "what about its weaknesses?" inherit the previous turn's Pokémon.
    if not q.pokemon and history_pokemon and q.intent == "lookup" and not q.types and not q.region:
        q.pokemon = list(history_pokemon)
        if EVOLVE.search(low):
            q.intent = "evolution"   # "what does it evolve into?"
    return q
