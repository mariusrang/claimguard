"""Text helpers: tokenizer for BM25, sentence splitter, number / negation detection."""

from __future__ import annotations

import re

# a short stopword list is enough for BM25 on abstracts (english + a few french ones
# because the french test set also goes through the lexical baseline)
STOPWORDS = frozenset(
    """a an the of in on at to for from by with and or is are was were be been it its this that
    these those as than which who whom into over under between we our their there here also
    le la les un une des du de et ou est sont dans pour par sur au aux ce cette ces que qui""".split()
)

NEGATION_WORDS = frozenset(
    """not no never none neither nor cannot without n't fails failed lack lacks absence
    ne pas jamais aucun aucune sans ni""".split()
)

_TOKEN_RE = re.compile(r"[a-zà-ÿ0-9]+(?:[.,][0-9]+)*|n't")
# Numbers. The order of the alternatives matters (the first one that matches wins):
#   1 200 / 1\u202f200     thousands with a (thin / non-breaking / plain) space, groups of exactly 3 digits
#   1,200,000.5           english thousands with commas
#   1.200.000,5           thousands with dots, only when there are 2+ groups (one ".250" is a decimal)
#   4.5 / 4,5 / 12        plain number, "." or "," as the decimal mark
# A plain space only joins groups when the first group has 1 to 3 digits, so "In 2020 100
# patients" stays two numbers (2020 and 100).
_NUMBER_RE = re.compile(
    r"(?<![\d.,])(?:"
    r"\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?![\d.,]\d)"
    r"|\d{1,3}(?:,\d{3})+(?:\.\d+)?"
    r"|\d{1,3}(?:\.\d{3}){2,}(?:,\d+)?"
    r"|\d+(?:[.,]\d+)?"
    r")"
)
# things that end with a dot but are not the end of a sentence (matched as whole words)
_ABBREV_RE = re.compile(
    r"(?:^|[\s(\[])(?:e\.g|i\.e|et al|fig|figs|vs|dr|mr|mrs|ms|approx|cf|ca|resp)\.$", re.IGNORECASE
)
# "No." and "Art." are abbreviations only before a number ("No. 5"); "No." alone is an answer
_ABBREV_BEFORE_NUMBER_RE = re.compile(r"(?:^|[\s(\[])(?:no|art|nos|vol|p|pp)\.$", re.IGNORECASE)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-Ý0-9\"'(\[])")


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Lowercase + regex tokenizer. Good enough for lexical matching."""
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences with a regex (and glue back abbreviations)."""
    text = " ".join(text.split())  # normalise whitespace first
    if not text:
        return []
    parts = _SENT_SPLIT_RE.split(text)
    sentences: list[str] = []
    for part in parts:
        # if the previous chunk ended with an abbreviation, it was a false split
        if sentences and (
            _ABBREV_RE.search(sentences[-1]) or (_ABBREV_BEFORE_NUMBER_RE.search(sentences[-1]) and part[:1].isdigit())
        ):
            sentences[-1] = sentences[-1] + " " + part
        else:
            sentences.append(part)
    return [s.strip() for s in sentences if s.strip()]


def normalize_number(raw: str) -> str:
    """Turn a number written by a person into a comparable string.

    '1,200' / '1 200' / '1.200.000' -> '1200' / '1200' / '1200000' (thousands separators)
    '4,5' / '4.50' / '1.250'        -> '4.5' / '4.5' / '1.25'       (decimal mark)
    Only the shapes matched by _NUMBER_RE come here, so a separator is a thousands
    separator only in the unambiguous cases (see the comment above _NUMBER_RE)."""
    s = raw.replace(" ", "").replace("\u00a0", "").replace("\u202f", "")
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        s = s.replace(",", "")
    elif re.fullmatch(r"\d{1,3}(?:\.\d{3}){2,}(?:,\d+)?", s):
        s = s.replace(".", "").replace(",", ".")
    else:
        s = s.replace(",", ".")
    try:
        value = float(s)
    except ValueError:
        return s
    return str(int(value)) if value == int(value) else repr(value)


def extract_numbers(text: str) -> list[str]:
    """All the numbers of a text, normalised (so 4,5 % and 4.5% match)."""
    return [normalize_number(m) for m in _NUMBER_RE.findall(text)]


def has_negation(text: str) -> bool:
    """True if the text contains an explicit negation word."""
    tokens = _TOKEN_RE.findall(text.lower())
    return any(t in NEGATION_WORDS for t in tokens)
