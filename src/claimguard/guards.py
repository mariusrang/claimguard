"""Checks applied after the verifier, for the two failures the NLI model cannot see well.

1. Quantities. The verifier reads "a personal contribution of 10,000 euros" against "the
   minimum contribution is 10% of the project" and says SUPPORTED: the words match, the
   numbers do not. quantity_problem() compares the numbers of the claim with the numbers of
   the passage that supports it: a number that is missing, a different unit (10 % vs 10
   euros) or an opposite bound ("at least" vs "at most") is reported.
2. Conflicting passages. With noisy-OR, one passage that supports and one that contradicts
   still give one label. conflicting_passages() says when two passages disagree strongly,
   so the decision becomes CONFLICT and the user reads both.

These checks never turn a verdict into its opposite. A SUPPORTED verdict with a quantity
problem becomes UNCERTAIN (the user checks it), with the reason as a note.
"""

from __future__ import annotations

import re

import numpy as np

from claimguard import REFUTED, SUPPORTED
from claimguard.text import _NUMBER_RE, normalize_number

# unit written right after the number -> one canonical name
_UNITS = {
    "%": "%",
    "percent": "%",
    "per cent": "%",
    "pct": "%",
    "€": "eur",
    "eur": "eur",
    "euro": "eur",
    "euros": "eur",
    "$": "usd",
    "usd": "usd",
    "dollar": "usd",
    "dollars": "usd",
    "£": "gbp",
    "gbp": "gbp",
    "pound": "gbp",
    "pounds": "gbp",
    "year": "year",
    "years": "year",
    "yr": "year",
    "yrs": "year",
    "month": "month",
    "months": "month",
    "week": "week",
    "weeks": "week",
    "day": "day",
    "days": "day",
    "hour": "hour",
    "hours": "hour",
    "h": "hour",
    "minute": "min",
    "minutes": "min",
    "min": "min",
    "mg": "mg",
    "g": "g",
    "kg": "kg",
    "µg": "ug",
    "ug": "ug",
    "ml": "ml",
    "l": "l",
    "mm": "mm",
    "cm": "cm",
    "m": "m",
    "km": "km",
    "fold": "fold",
    "times": "fold",
    "x": "fold",
    "patients": "people",
    "people": "people",
    "participants": "people",
    "subjects": "people",
    "°c": "degC",
    "° c": "degC",
    "degrees celsius": "degC",
    "c°": "degC",
    "°f": "degF",
    "degrees fahrenheit": "degF",
    "degrees": "deg",
    "°": "deg",
    "ppm": "ppm",
    "ppb": "ppb",
    "tonnes": "t",
    "tons": "t",
    "tonne": "t",
    "ton": "t",
    "gigatonnes": "Gt",
    "gt": "Gt",
    "metres": "m",
    "meters": "m",
    "metre": "m",
    "meter": "m",
    "feet": "ft",
    "ft": "ft",
    "foot": "ft",
    "inches": "in",
    "inch": "in",
    "miles": "mi",
    "mile": "mi",
    "km2": "km2",
    "square kilometres": "km2",
    "w/m2": "W/m2",
    "watts": "W",
    "kwh": "kWh",
    "mph": "mph",
    "species": "count",
    "countries": "count",
    "cases": "count",
    "deaths": "count",
}
_UNIT_RE = re.compile(
    r"\s?(" + "|".join(sorted((re.escape(u) for u in _UNITS), key=len, reverse=True)) + r")(?![a-z])",
    re.IGNORECASE,
)
# a number right after an acronym or one of these words is part of a name ("PGE 2", "type 2 diabetes")
_NAME_BEFORE = re.compile(r"(?:\b[A-Z]{2,}[a-z]?|\b(?:type|phase|grade|stage|class|group|chromosome|exon))\s$")
_CURRENCY_BEFORE = {"€": "eur", "$": "usd", "£": "gbp"}
# scale written after the number ("30 million"): multiplies the value, it is not a unit
_SCALES = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "mn": 1e6, "billion": 1e9, "bn": 1e9, "trillion": 1e12}
_SCALE_RE = re.compile(r"\s?(thousand|million|billion|trillion|mn|bn)\b", re.IGNORECASE)
# approximate values, and bounds that must touch the number ("over 116,700 cases")
_APPROX = ("about", "approximately", "around", "roughly", "nearly", "almost", "some", "circa", "an estimated")
_NEXT_TO = {"over": "lower", "under": "upper", "up to": "upper", "fewer than": "upper"}

# bound written in the 6 words before the number ("the minimum contribution is 10%").
# Longest phrases first, so "no less than" is not read as "less than". "over" and "from" are
# left out on purpose: "over 20 years" is a duration, not a bound.
_LOWER = (
    "no less than",
    "at least",
    "a minimum of",
    "minimum of",
    "minimum",
    "more than",
    "greater than",
    "higher than",
    "above",
    "exceeding",
)
_UPPER = (
    "no more than",
    "at most",
    "a maximum of",
    "maximum of",
    "maximum",
    "less than",
    "lower than",
    "fewer than",
    "under",
    "below",
    "up to",
    "capped at",
    "limited to",
)
_BOUNDS = sorted([(p, "lower") for p in _LOWER] + [(p, "upper") for p in _UPPER], key=lambda x: -len(x[0]))


def quantities(text: str) -> list[dict]:
    """Every number of `text` with its unit and its bound, e.g. 'at least 10%' ->
    {'value': '10', 'unit': '%', 'bound': 'lower'}. Numbers glued to letters (GATA-3, H1N1,
    COVID-19) are names, not quantities, and are skipped."""
    out = []
    last_end = 0
    for m in _NUMBER_RE.finditer(text):
        start, end = m.span()
        previous_end, last_end = last_end, end
        before, after = text[max(0, start - 30) : start], text[end : end + 20]
        prev = text[start - 1] if start else " "
        prev2 = text[start - 2] if start > 1 else " "
        nxt = text[end] if end < len(text) else " "
        nxt2 = text[end + 1] if end + 1 < len(text) else " "
        is_name = (
            prev.isalpha()
            or (prev == "-" and prev2.isalnum())  # GATA-3, COVID-19, H1N1
            or (nxt.isalpha() and not _UNIT_RE.match(after))  # 5HT, 3D
            or (nxt == "-" and nxt2.isalpha())  # 3-kinase, 0-UTR
            or prev == "/"
            or nxt == "/"  # MEK 1/2, ratios
            or (prev in "([" and nxt in ")]")  # reference marks [3]
            or nxt == "("  # 25(OH)D
            or _NAME_BEFORE.search(text[max(0, start - 12) : start]) is not None  # PGE 2, type 2, phase 3
        )
        if is_name:
            continue
        unit = None
        um = _UNIT_RE.match(after)
        if um:
            unit = _UNITS[um.group(1).lower()]
        elif before.rstrip()[-1:] in _CURRENCY_BEFORE:
            unit = _CURRENCY_BEFORE[before.rstrip()[-1]]
        # the bound must be in the same clause and after the previous number
        before = text[max(0, start - 60, previous_end) : start]
        before = re.split(r"[,;:()]| and | or | but ", before)[-1]
        words = re.findall(r"[a-z]+", before.lower())
        tail = " " + " ".join(words[-6:]) + " "
        bound = next((kind for phrase, kind in _BOUNDS if f" {phrase} " in tail), None)
        last = " " + " ".join(words[-2:]) + " "
        near = next((kind for phrase, kind in _NEXT_TO.items() if last.endswith(f" {phrase} ")), None)
        approx = any(last.endswith(f" {a} ") for a in _APPROX)
        sm = _SCALE_RE.match(after)
        scale = _SCALES[sm.group(1).lower()] if sm else 1.0
        if sm:  # "$50 million dollars", "30 million people": the unit comes after the scale
            um2 = _UNIT_RE.match(after[sm.end() :])
            if um2:
                unit = _UNITS[um2.group(1).lower()]
        number = float(normalize_number(m.group())) if re.fullmatch(r"[0-9.]+", normalize_number(m.group())) else None
        decimals = len(normalize_number(m.group()).split(".")[1]) if "." in normalize_number(m.group()) else 0
        out.append(
            {
                "value": normalize_number(m.group()),
                "number": None if number is None else number * scale,
                "step": scale * 10 ** (-decimals),  # precision of the number as written
                "bound2": near or bound or ("approx" if approx else None),
                "unit": unit,
                "bound": bound,
                "raw": m.group(),
                "start": start,
                "end": end,
            }
        )
    return out


def quantity_problem_v1(claim: str, passages: list[str]) -> str:
    """First version (sessions 6): every quantity of the claim must appear with the same value.
    Too strict: it rejects bounded or rounded claims ("less than 30 million" for 21,811,600),
    90% of the correct VitaminC claims (report, Table 6). Kept to reproduce that result."""
    found = [q for p in passages for q in quantities(p)]
    for q in quantities(claim):
        same_value = [f for f in found if f["value"] == q["value"]]
        if not same_value:
            return f"the number {q['raw']} of the sentence is not in the passage"
        if q["unit"] and all(f["unit"] and f["unit"] != q["unit"] for f in same_value):
            return f"{q['raw']} has a different unit in the passage ({same_value[0]['unit']}, not {q['unit']})"
        if q["bound"] and all(f["bound"] and f["bound"] != q["bound"] for f in same_value):
            return (
                f"the passage gives {q['raw']} as {'a minimum' if same_value[0]['bound'] == 'lower' else 'a maximum'}"
            )
    return ""


def _satisfies(q: dict, f: dict) -> bool:
    """Does the passage quantity f back the claim quantity q? Values are compared after the
    scale ("30 million"), with the bound of the claim and the precision it was written with."""
    if q["number"] is None or f["number"] is None:
        return q["value"] == f["value"]
    if q["unit"] and f["unit"] and q["unit"] != f["unit"]:
        return False
    v, e, kind = q["number"], f["number"], q["bound2"]
    if kind == "lower":  # "more than 50%": the passage value must be at least 50, and not a maximum
        return e >= v and f["bound2"] != "upper"
    if kind == "upper":
        return e <= v and f["bound2"] != "lower"
    if kind == "approx":
        return abs(e - v) <= 0.1 * abs(v) + q["step"] / 2
    # an exact value: equal at the precision of the claim ("21.8 million" for 21,811,600), and
    # the passage must not give it as a bound in one direction only
    return abs(e - v) <= q["step"] / 2 + 1e-9 and f["bound2"] in (None, "approx")


def quantity_problem(claim: str, passages: list[str]) -> str:
    """'' if every quantity of the claim is backed by a quantity of the passages, else the reason
    shown to the user. Version 2: designed on VitaminC dev pairs (session 6b), see the report."""
    found = [q for p in passages for q in quantities(p)]
    for q in quantities(claim):
        if q["bound2"] in ("lower", "upper") and q["number"]:
            # a bound is checked against the passage's counterpart: the comparable quantity with
            # the closest value ("at most 10%" vs "a minimum of 10%", not vs another rate of 3.45%)
            comparable = [f for f in found if f["number"] and not (q["unit"] and f["unit"] and q["unit"] != f["unit"])]
            if comparable:
                f = min(comparable, key=lambda f: abs(np.log(abs(f["number"]) + 1e-12) - np.log(abs(q["number"]))))
                if _satisfies(q, f):
                    continue
        elif any(_satisfies(q, f) for f in found):
            continue
        same_unit = [f for f in found if q["unit"] and f["unit"] == q["unit"]]
        if q["bound2"] in ("lower", "upper") and same_unit:
            word = "at least" if q["bound2"] == "lower" else "at most"
            unit = "" if not q["unit"] else (q["unit"] if q["unit"] == "%" else " " + q["unit"])
            return f"the passage does not give {word} {q['raw']}{unit}"
        return f"the number {q['raw']} of the sentence is not in the passage"
    return ""


def conflicting_passages(probs: np.ndarray, min_prob: float = 0.5) -> bool:
    """True if one passage supports and another contradicts, both with probability >= min_prob."""
    probs = np.asarray(probs).reshape(-1, 3)
    return bool((probs[:, SUPPORTED] >= min_prob).any() and (probs[:, REFUTED] >= min_prob).any())
