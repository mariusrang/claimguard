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
    "million": "million",
    "billion": "billion",
    "trillion": "trillion",
    "thousand": "thousand",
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
        tail = " " + " ".join(re.findall(r"[a-z]+", before.lower())[-6:]) + " "
        bound = next((kind for phrase, kind in _BOUNDS if f" {phrase} " in tail), None)
        out.append(
            {
                "value": normalize_number(m.group()),
                "unit": unit,
                "bound": bound,
                "raw": m.group(),
                "start": start,
                "end": end,
            }
        )
    return out


def quantity_problem(claim: str, passages: list[str]) -> str:
    """'' if every quantity of the claim is found in the passages, else the reason (shown to the user)."""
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


def conflicting_passages(probs: np.ndarray, min_prob: float = 0.5) -> bool:
    """True if one passage supports and another contradicts, both with probability >= min_prob."""
    probs = np.asarray(probs).reshape(-1, 3)
    return bool((probs[:, SUPPORTED] >= min_prob).any() and (probs[:, REFUTED] >= min_prob).any())
