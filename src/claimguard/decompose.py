"""Split an LLM answer into checkable claims, without losing any sentence silently.

One sentence (or one bullet of a list) = one claim. Every sentence gets a status:

- "claim":       checked against the documents (polite openings are removed first)
- "too_short":   a statement too short to check reliably ("Fees: none." is kept, "Yes." is not);
                 it is shown and counted as NOT CHECKED, so the user still sees it
- "ignored":     not a statement at all: a question, or a sentence that is ONLY courtesy
                 ("Thanks!", "Hope this helps.", "Sure."); listed under the summary.
                 A sentence that starts politely but says something else is checked.

Known limit: pronouns are not resolved ("It also reduces..." stays as is). A small LLM
doing the decomposition is listed as future work in the report.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from claimguard.text import split_sentences, tokenize

# Openings removed before checking; the rest of the sentence is still checked.
# Interjections ("Sure", "Great", "Yes") only count when punctuation follows them, so
# "Great Britain left the EU" or "Yes Bank is..." keep their first word.
_LEAD_IN = re.compile(
    r"^(?:(?:sure|of course|certainly|okay|ok|yes|no|absolutely|great|good question|great question)\s*[,!:;—-]\s*"
    r"|(?:please\s+)?note\s+that\s+|please note[,:]\s*|importantly[,:]\s*"
    r"|here (?:is|are) (?:the |a |my )?(?:key point|answer|summary|main point|short answer)s?\s*:\s*"
    r"|to (?:sum up|summari[sz]e)[,:]\s*|in short[,:]\s*"
    r"|i (?:think|believe)(?: that)?\s+|in my opinion[,:]\s*|as an ai[^,]{0,40},\s*)",
    re.IGNORECASE,
)
# Whole sentences that state nothing that could be true or false. They must match the
# WHOLE sentence: "Thanks to a new policy, early repayment is free" starts like a thank-you
# but is a claim, and it is checked.
_TAIL = r"[\s.!,:;)]*$"
_NOT_A_STATEMENT = re.compile(
    r"^(?:"
    r"(?:thanks|thank you)(?: (?:so much|a lot|very much))?(?: for (?:asking|your question|reading|your patience))?"
    r"|(?:i )?hope (?:this|that|it) helps(?: you)?(?: a bit| a little)?"
    r"|feel free to (?:ask|reach out|contact me|get in touch|let me know)(?: if you have (?:any |more |other )?questions)?"
    r"|let me know if you (?:have|need) (?:any |more |other )?(?:questions|help|details|information)"
    r"|(?:i'?m |i am )?happy to help|you'?re welcome|good luck|no problem"
    r"|here (?:it is|you go|you are)"
    r"|here (?:is|are) (?:the |a |some |my )?(?:answer|summary|details|information|overview|breakdown)"
    r"|sure|of course|certainly|absolutely|okay|ok|yes|no|great|perfect|good question|great question"
    r")" + _TAIL,
    re.IGNORECASE,
)


@dataclass
class Segment:
    """One sentence of the answer and what we do with it."""

    original: str  # the sentence as written in the answer
    text: str  # what is checked (opening removed)
    status: str  # "claim", "too_short" or "ignored"
    reason: str = ""


def _strip_lead_in(sentence: str) -> str:
    """Remove polite openings, possibly several ("Sure, please note that ...")."""
    previous = None
    while previous != sentence:
        previous = sentence
        sentence = _LEAD_IN.sub("", sentence, count=1).strip()
    return sentence[:1].upper() + sentence[1:] if sentence else sentence


_BULLET = re.compile(r"^\s*(?:[-*•–]|\d{1,2}[.)])\s+")


def answer_blocks(answer: str) -> list[str]:
    """Cut an answer into blocks before splitting sentences, so a bullet list without final
    dots gives one claim per bullet instead of one long claim.

    A new block starts at a blank line, at a list item, after a list item, and after a line
    that ends with . ! ? : or ;. Otherwise lines are joined: a paragraph wrapped over several
    lines stays one block."""
    blocks: list[list[str]] = []
    previous_closed = True
    for line in answer.replace("\r\n", "\n").split("\n"):
        if not line.strip():
            previous_closed = True
            continue
        is_item = bool(_BULLET.match(line))
        line = _BULLET.sub("", line).strip()
        if previous_closed or is_item:
            blocks.append([line])
        else:
            blocks[-1].append(line)
        previous_closed = is_item or line.endswith((".", "!", "?", ":", ";"))
    return [" ".join(" ".join(b).split()) for b in blocks]


def analyse_answer(answer: str, min_tokens: int = 2) -> list[Segment]:
    """Give a status to every sentence of `answer` (nothing is dropped silently)."""
    segments = []
    for raw in (s for block in answer_blocks(answer) for s in split_sentences(block)):
        original = raw.strip()
        if not original:
            continue
        if original.endswith("?"):
            segments.append(Segment(original, original, "ignored", "a question is not a statement"))
            continue
        if original.endswith(":") and len(original.split()) <= 8:
            segments.append(Segment(original, original, "ignored", "a heading that introduces a list"))
            continue
        text = _strip_lead_in(original)
        if not text or _NOT_A_STATEMENT.match(text):
            segments.append(Segment(original, text, "ignored", "not a factual statement"))
        elif len(tokenize(text)) < min_tokens:
            segments.append(Segment(original, text, "too_short", "too short to check reliably"))
        else:
            segments.append(Segment(original, text, "claim"))
    return segments


def split_into_claims(answer: str, min_tokens: int = 2) -> list[str]:
    """Only the sentences that will be checked (kept for the experiments and tests)."""
    return [s.text for s in analyse_answer(answer, min_tokens) if s.status == "claim"]
