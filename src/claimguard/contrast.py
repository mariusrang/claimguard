"""Contrast set: small edits of SUPPORTED claims that should break the support.

I take (claim, evidence) pairs that are SUPPORTED and change ONE thing in the claim:
- number  : 30% -> 3%, 12 -> 120 ...
- negation: "X increases Y" -> "X does not increase Y" (or remove an existing "not")
- antonym : increase <-> decrease, higher <-> lower ...

After the edit the evidence should not support the claim any more. A verifier
that still answers SUPPORTED was matching words, not checking the meaning.
These are the errors that hurt the most in practice (wrong amounts, wrong
thresholds), which is why this test is focused on them.

The labels come from rules, so a few edited claims may still be true by
accident. I report the "flip rate" (prediction is no longer SUPPORTED) and I
check a sample by hand (see the report).
"""

from __future__ import annotations

import random
import re

ANTONYMS = [
    ("increase", "decrease"),
    ("increases", "decreases"),
    ("increased", "decreased"),
    ("higher", "lower"),
    ("more", "less"),
    ("high", "low"),
    ("promotes", "inhibits"),
    ("promote", "inhibit"),
    ("activates", "suppresses"),
    ("positive", "negative"),
    ("positively", "negatively"),
    ("reduces", "raises"),
    ("reduced", "elevated"),
    ("upregulated", "downregulated"),
    ("gain", "loss"),
    ("improves", "worsens"),
    ("greater", "smaller"),
    ("before", "after"),
]
_ANTONYM_MAP = {}
for _a, _b in ANTONYMS:
    _ANTONYM_MAP[_a] = _b
    _ANTONYM_MAP[_b] = _a

_NUMBER_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.]*\d)")
_AUX_RE = re.compile(r"\b(is|are|was|were|can|does|do|did|has|have|will|may)\b(?! not)")
_NOT_RE = re.compile(r"\b(is|are|was|were|can|does|do|did|has|have|will|may) not\b")


def perturb_number(claim: str, rng: random.Random) -> str | None:
    """Change one number of the claim (x10, /10 or +50%)."""
    matches = list(_NUMBER_RE.finditer(claim))
    if not matches:
        return None
    m = rng.choice(matches)
    value = float(m.group(1))
    options = [value * 10, value / 10, value * 1.5 + 1]
    # keep the candidates that really differ and are still "nice" numbers
    options = [o for o in options if abs(o - value) > 1e-9]
    new_value = rng.choice(options)
    is_int = "." not in m.group(1) and float(new_value).is_integer()
    new_text = str(int(new_value)) if is_int else f"{new_value:.2f}".rstrip("0").rstrip(".")
    return claim[: m.start(1)] + new_text + claim[m.end(1) :]


def perturb_negation(claim: str, rng: random.Random) -> str | None:
    """Add 'not' after the first auxiliary verb, or remove an existing 'not'."""
    if _NOT_RE.search(claim):
        return _NOT_RE.sub(lambda m: m.group(1), claim, count=1)
    m = _AUX_RE.search(claim)
    if m is None:
        return None
    return claim[: m.end()] + " not" + claim[m.end() :]


def perturb_antonym(claim: str, rng: random.Random) -> str | None:
    """Swap one direction word with its opposite (increase -> decrease...)."""
    words = claim.split(" ")
    positions = [i for i, w in enumerate(words) if w.lower().strip(".,;:") in _ANTONYM_MAP]
    if not positions:
        return None
    i = rng.choice(positions)
    core = words[i].strip(".,;:")
    new = _ANTONYM_MAP[core.lower()]
    if core[0].isupper():
        new = new.capitalize()
    words[i] = words[i].replace(core, new)
    return " ".join(words)


PERTURBATIONS = {"number": perturb_number, "negation": perturb_negation, "antonym": perturb_antonym}


def build_contrast_set(pairs: list[dict], seed: int = 13) -> list[dict]:
    """pairs = [{"id", "claim", "document"}] of SUPPORTED claims -> edited versions.

    Every perturbation that applies to a claim gives one new example.
    """
    rng = random.Random(seed)
    out = []
    for pair in pairs:
        for kind, fn in PERTURBATIONS.items():
            new_claim = fn(pair["claim"], rng)
            if new_claim is None or new_claim == pair["claim"]:
                continue
            out.append(
                {
                    "id": f"{pair['id']}-{kind}",
                    "original_claim": pair["claim"],
                    "claim": new_claim,
                    "document": pair["document"],
                    "label": "REFUTED",  # expected: at least "not supported any more"
                    "perturbation": kind,
                }
            )
    return out


# --------------------------------------------------------------------------- numeric contrast set v2
#
# The first contrast set changed any digit of the claim, including digits inside names
# (GATA-3 -> GATA-5.5): 15 of its 20 "number" edits were not quantity edits. Version 2 only
# edits quantities WITH A UNIT that also appear in the evidence (claimguard.guards.quantities
# skips names), and every edit is listed in a sheet that I check by hand before scoring.

_FLIP_BOUND = {
    "at least": "at most",
    "at most": "at least",
    "more than": "less than",
    "less than": "more than",
    "fewer than": "more than",
    "greater than": "less than",
    "higher than": "lower than",
    "lower than": "higher than",
    "above": "below",
    "below": "above",
    "up to": "at least",
    "minimum": "maximum",
    "maximum": "minimum",
    "no more than": "no less than",
    "no less than": "no more than",
}


def _format_like(raw: str, value: float) -> str:
    """Write `value` with the same style as `raw` (decimals, thousands commas)."""
    decimals = len(raw.split(".")[1]) if "." in raw and "," not in raw else 0
    if decimals:
        return f"{value:.{decimals}f}"
    value = int(round(value))
    return f"{value:,}" if "," in raw else str(value)


def edit_quantity(claim: str, evidence: str, rng: random.Random) -> list[dict]:
    """Edits of the claim that break the support: one changed value per quantity with a unit
    that the evidence also contains, and one flipped bound ("at least" -> "at most") if any."""
    from claimguard.guards import quantities

    ev_values = {q["value"] for q in quantities(evidence)}
    edits = []
    for q in quantities(claim):
        if not q["unit"] or q["value"] not in ev_values:
            continue
        value = float(q["value"])
        if q["unit"] is None and value.is_integer() and 1500 <= value <= 2100:  # a date
            candidates = [value + d for d in (-20, -10, 10, 20)]
        elif value == 0:
            candidates = [5.0, 10.0]
        else:
            candidates = [value * 2, value * 3, value / 2] if value >= 2 else [value * 2, value * 3, value + 1]
        new = None
        for c in rng.sample(candidates, len(candidates)):
            text = _format_like(q["raw"], c)
            from claimguard.text import normalize_number

            if normalize_number(text) not in ev_values and normalize_number(text) != q["value"]:
                new = text
                break
        if new is None:
            continue
        edits.append(
            {"kind": "value", "claim": claim[: q["start"]] + new + claim[q["end"] :], "changed": f"{q['raw']} -> {new}"}
        )
        break  # one value edit per pair: the pairs stay independent
    for phrase, flipped in sorted(_FLIP_BOUND.items(), key=lambda x: -len(x[0])):
        m = re.search(r"\b" + re.escape(phrase) + r"\b", claim, re.IGNORECASE)
        if m and any(q["unit"] and q["bound"] and q["value"] in ev_values for q in quantities(claim)):
            new_claim = claim[: m.start()] + flipped + claim[m.end() :]
            edits.append({"kind": "bound", "claim": new_claim, "changed": f"{phrase} -> {flipped}"})
            break
    return edits


def build_numeric_contrast(pairs: list[dict], seed: int = 13) -> list[dict]:
    """pairs = [{"id", "claim", "evidence"}] that are SUPPORTED -> rows for the original
    (expected SUPPORTED) and its edits (expected NOT supported)."""
    rng = random.Random(seed)
    rows = []
    seen_claims = set()
    for pair in pairs:
        if pair["claim"] in seen_claims:  # one pair per claim, so the pairs stay independent
            continue
        edits = edit_quantity(pair["claim"], pair["evidence"], rng)
        if not edits:
            continue
        seen_claims.add(pair["claim"])
        rows.append(
            {
                "id": f"{pair['id']}-orig",
                "pair": pair["id"],
                "kind": "original",
                "claim": pair["claim"],
                "evidence": pair["evidence"],
                "expected": "SUPPORTED",
                "changed": "",
            }
        )
        for e in edits:
            rows.append(
                {
                    "id": f"{pair['id']}-{e['kind']}",
                    "pair": pair["id"],
                    "kind": e["kind"],
                    "claim": e["claim"],
                    "evidence": pair["evidence"],
                    "expected": "NOT_SUPPORTED",
                    "changed": e["changed"],
                }
            )
    return rows


def vitaminc_numeric_pairs(rows: list[dict], n_pairs: int = 150, seed: int = 13) -> list[dict]:
    """Real contrast pairs from VitaminC (Schuster et al., 2021): the SAME evidence with one
    claim it supports and one it refutes, written by annotators from Wikipedia revisions.
    Kept only when both claims hold a quantity with a unit and differ in that quantity."""
    from claimguard.guards import quantities

    by_evidence: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("label") in ("SUPPORTS", "REFUTES"):
            by_evidence.setdefault(r["evidence"], []).append(r)
    pairs: list[dict] = []
    for evidence, group in by_evidence.items():
        sup = [r for r in group if r["label"] == "SUPPORTS"]
        ref = [r for r in group if r["label"] == "REFUTES"]
        for s in sup:
            qs = {(q["value"], q["unit"]) for q in quantities(s["claim"]) if q["unit"]}
            match = None
            for r in ref:
                qr = {(q["value"], q["unit"]) for q in quantities(r["claim"]) if q["unit"]}
                if qs and qr and qs != qr and {u for _, u in qs} & {u for _, u in qr}:
                    match = r
                    break
            if match:
                pairs.append(
                    {
                        "evidence": evidence,
                        "supported": s["claim"],
                        "refuted": match["claim"],
                        "id": str(s.get("unique_id", len(pairs))),
                    }
                )
                break
    rng = random.Random(seed)
    rng.shuffle(pairs)
    return pairs[:n_pairs]
