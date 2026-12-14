"""Headless Korean chosung (초성) extraction and query helpers shared by Web API and legacy GUI."""

from __future__ import annotations

CHOSUNG_LIST: tuple[str, ...] = (
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ",
    "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
)
CHOSUNG_SET: frozenset[str] = frozenset(CHOSUNG_LIST)


def extract_chosung(text: str, *, keep_non_hangul: bool = True) -> str:
    """Extract Korean initial consonants (초성) from Hangul syllables.

    When `keep_non_hangul` is True (default), non-whitespace non-Hangul characters
    are preserved in lowercase so mixed queries (e.g. 'w', 'ex') still match.
    """
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            out.append(CHOSUNG_LIST[(code - 0xAC00) // 588])
        elif ch in CHOSUNG_SET:
            out.append(ch)
        elif keep_non_hangul and not ch.isspace():
            out.append(ch.lower())
    return "".join(out)


def is_chosung_query(query: str) -> bool:
    """Return True iff `query` contains at least one character and every non-space char is a chosung."""
    stripped = "".join(ch for ch in query if not ch.isspace())
    return bool(stripped) and all(ch in CHOSUNG_SET for ch in stripped)
