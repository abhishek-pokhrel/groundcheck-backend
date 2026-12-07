"""Split an AI answer into sentence-level claims, keeping offsets into the ORIGINAL answer."""

import re

from app.pipeline.text import sentence_spans, word_count
from app.pipeline.types import Claim

MIN_WORDS = 3
SEMICOLON_MIN_WORDS = 5

# Leading list markers: "- ", "* ", "• ", "1. ", "2) ", "## " (markdown headings).
_PREFIX = re.compile(r"^[ \t]*(?:[-*+•]|\d+[.)]|#{1,6})[ \t]+")
_FILLER = re.compile(
    r"^(?:i hope (?:this|that|it)\b|hope (?:this|that|it)\b|let me know\b|feel free to\b"
    r"|please let me know\b|happy to help\b|i(?:'m| am) happy to\b|glad to help\b"
    r"|thanks?(?: you)?\b|is there anything else\b|if you have any (?:other |more )?questions\b"
    r"|don't hesitate to\b|do not hesitate to\b)",
    re.IGNORECASE,
)
# "Based on the given passages, ..." / "According to the provided text, ...": the lead-in says where
# the answer comes from; the claim is what follows it. Offsets still point into the original answer.
_LEAD_IN = re.compile(
    r"^(?:based on|according to|as per|from)\s+(?:the\s+)?"
    r"(?:(?:given|provided|above|following|available|these|those)\s+)*"
    r"(?:passages?|information|context|text|documents?|content|sources?)"
    r"(?:\s+(?:provided|given|above))?\s*,\s*",
    re.IGNORECASE,
)


def _split_semicolons(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Split on ';' only when both neighbouring parts have enough words."""
    segment = text[start:end]
    parts: list[tuple[int, int]] = []
    pos = 0
    for piece in segment.split(";"):
        parts.append((start + pos, start + pos + len(piece)))
        pos += len(piece) + 1
    merged: list[tuple[int, int]] = [parts[0]]
    for p_start, p_end in parts[1:]:
        m_start, m_end = merged[-1]
        if (
            word_count(text[m_start:m_end]) >= SEMICOLON_MIN_WORDS
            and word_count(text[p_start:p_end]) >= SEMICOLON_MIN_WORDS
        ):
            merged.append((p_start, p_end))
        else:
            merged[-1] = (m_start, p_end)
    return merged


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    """Shrink (start, end) past whitespace and a trailing ';'."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and (text[end - 1].isspace() or text[end - 1] == ";"):
        end -= 1
    return start, end


def split_claims(answer: str) -> list[Claim]:
    claims: list[Claim] = []
    line_start = 0
    for line in answer.splitlines(keepends=True):
        body_start = line_start
        prefix = _PREFIX.match(line)
        if prefix:
            body_start += prefix.end()
        body = answer[body_start : line_start + len(line.rstrip("\r\n"))]
        line_start += len(line)
        if not body.strip():
            continue
        for s_start, s_end in sentence_spans(body, body_start):
            for c_start, c_end in _split_semicolons(answer, s_start, s_end):
                c_start, c_end = _trim(answer, c_start, c_end)
                lead = _LEAD_IN.match(answer[c_start:c_end])
                if lead:
                    c_start += lead.end()
                text = answer[c_start:c_end]
                # A sentence ending in ":" only introduces a list, so it claims nothing itself.
                if word_count(text) < MIN_WORDS or _FILLER.match(text) or text.endswith(":"):
                    continue
                claims.append(Claim(len(claims), text, c_start, c_end))
    return claims
