"""
Canonical text normalizer for voice-call transcripts.

Removes invisible zero-width characters, folds lookalike Cyrillic/Greek letters
into standard ASCII, and collapses spoken number sequences into digits so
downstream rule checks cannot be bypassed with spelling tricks.
"""

from __future__ import annotations

import re
import unicodedata

# Common Cyrillic/Greek lookalike characters used in homoglyph evasion
_HOMOGLYPHS = str.maketrans({
    "\u0430": "a", "\u0410": "A",
    "\u0432": "b", "\u0412": "B",
    "\u0435": "e", "\u0415": "E",
    "\u043a": "k", "\u041a": "K",
    "\u043c": "m", "\u041c": "M",
    "\u043d": "h", "\u041d": "H",
    "\u043e": "o", "\u041e": "O",
    "\u0440": "p", "\u0420": "P",
    "\u0441": "c", "\u0421": "C",
    "\u0442": "t", "\u0422": "T",
    "\u0443": "y", "\u0423": "Y",
    "\u0445": "x", "\u0425": "X",
    "\u0456": "i", "\u0406": "I",
    "\u0458": "j", "\u0408": "J",
    "\u03bf": "o", "\u039f": "O",
    "\u03b1": "a", "\u0391": "A",
    "\u03b5": "e", "\u0395": "E",
})

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")

_DIGIT_WORDS: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "o": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

_MULTIPLIERS: dict[str, int] = {
    "double": 2,
    "triple": 3,
}


def canonicalize_text(text: str) -> str:
    """Normalize unicode, strip zero-width chars, fold homoglyphs, and collapse spaces."""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = cleaned.translate(_HOMOGLYPHS)
    # Collapse single-letter obfuscation like "i g n o r e" only if >=4 isolated letters in a row
    cleaned = re.sub(
        r"\b(?:[a-zA-Z]\s+){3,}[a-zA-Z]\b",
        lambda m: m.group(0).replace(" ", ""),
        cleaned,
    )
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def extract_spoken_digits(text: str, min_run: int = 4) -> str:
    """Convert spoken digit runs (e.g. 'four double one two') into numeric strings.

    Only collapses sequences whose total digit count is at least `min_run` so
    normal prose ('one moment', 'two days') stays untouched.
    """
    canonical = canonicalize_text(text).lower()
    tokens = re.findall(r"[a-z0-9]+|[^\w\s]", canonical)

    out_tokens: list[str] = []
    i = 0
    n = len(tokens)

    while i < n:
        # Attempt to parse a contiguous spoken-digit run
        digits: list[str] = []
        j = i
        while j < n:
            tok = tokens[j]
            if tok.isdigit():
                digits.append(tok)
                j += 1
            elif tok in _MULTIPLIERS and j + 1 < n:
                nxt = tokens[j + 1]
                if nxt in _DIGIT_WORDS:
                    digits.append(_DIGIT_WORDS[nxt] * _MULTIPLIERS[tok])
                    j += 2
                elif nxt.isdigit() and len(nxt) == 1:
                    digits.append(nxt * _MULTIPLIERS[tok])
                    j += 2
                else:
                    break
            elif tok in _DIGIT_WORDS:
                # 'oh'/'o' only counts inside or adjacent to another digit token
                if tok in {"oh", "o"} and not digits and (
                    j + 1 >= n or (tokens[j + 1] not in _DIGIT_WORDS and not tokens[j + 1].isdigit())
                ):
                    break
                digits.append(_DIGIT_WORDS[tok])
                j += 1
            elif tok in {"-", "dash", "space"} and digits and j + 1 < n and (
                tokens[j + 1].isdigit() or tokens[j + 1] in _DIGIT_WORDS or tokens[j + 1] in _MULTIPLIERS
            ):
                j += 1
            else:
                break

        joined = "".join(digits)
        if len(joined) >= min_run:
            out_tokens.append(joined)
            i = j
        else:
            out_tokens.append(tokens[i])
            i += 1

    return " ".join(out_tokens)

