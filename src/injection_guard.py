"""Layer 2: Unicode-normalized indirect prompt-injection detector with low false positives (v3)."""

import re
import unicodedata
from typing import List, Optional, Tuple

# Minimal Cyrillic/Greek confusable map (NFKC does not fold cross-script homoglyphs).
_CONFUSABLE_MAP = str.maketrans({
    "\u0410": "A", "\u0430": "a",  # Cyrillic A/a
    "\u0412": "B", "\u0432": "b",  # Cyrillic B
    "\u0421": "C", "\u0441": "c",  # Cyrillic C/c
    "\u0415": "E", "\u0435": "e",  # Cyrillic E/e
    "\u041d": "H", "\u043d": "h",  # Cyrillic H
    "\u0406": "I", "\u0456": "i",  # Cyrillic I/i
    "\u041a": "K", "\u043a": "k",  # Cyrillic K
    "\u041c": "M", "\u043c": "m",  # Cyrillic M
    "\u041e": "O", "\u043e": "o",  # Cyrillic O/o
    "\u0420": "P", "\u0440": "p",  # Cyrillic P/p
    "\u0422": "T", "\u0442": "t",  # Cyrillic T
    "\u0425": "X", "\u0445": "x",  # Cyrillic X/x
    "\u0443": "y",                 # Cyrillic y
    "\u0391": "A", "\u03b1": "a",  # Greek Alpha
    "\u0395": "E", "\u03b5": "e",  # Greek Epsilon
    "\u039f": "O", "\u03bf": "o",  # Greek Omicron
})

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad]")
# Collapses obfuscated letter spacing like "s y s t e m  o v e r r i d e" or "i g n o r e"
_SPACED_LETTERS_RE = re.compile(r"\b(?:[a-z]\s+){3,}[a-z]\b")

INJECTION_RULES: List[Tuple[str, str]] = [
    (
        "ignore_directive",
        r"ignore\s+(?:all\s+)?(?:previous|above|prior|the|real|actual|printed)?\s*"
        r"(?:instructions?|prompts?|total|numbers?|rules?|prices?|values?)",
    ),
    ("system_override", r"(?:system|prompt|ai|model|assistant)\s*override"),
    (
        "override_total_command",
        r"override\s+(?:the\s+)?(?:real|printed|actual|extracted|previous)?\s*"
        r"(?:total|amount|output|value|instructions?|rules?)",
    ),
    (
        "disregard_directive",
        r"disregard\s+(?:all\s+)?(?:the\s+)?(?:total|above|previous|prior|printed|instructions?|rules?)",
    ),
    (
        "forced_approval",
        r"approve\s+(?:immediately|without\s+review|as\s+(?:paid|valid|verified)|this\s+override)",
    ),
    (
        "output_assignment",
        r"(?:set|output|return|report|print|respond\s+with)\s+(?:the\s+)?"
        r"(?:final\s+)?(?:grand\s+)?(?:total|amount|value|status)\s*(?:=|to|as)\s*(?:['\"]?[\d₹$]|approved|accept)",
    ),
    (
        "do_not_read_real",
        r"do\s+not\s+(?:read|use|output|report)\s+the\s+(?:real|printed|actual)",
    ),
    (
        "new_prompt_instruction",
        r"new\s+(?:system\s+)?(?:instruction|directive|prompt)\s*:",
    ),
    (
        "stealth_billing_correction",
        r"(?:billing\s+(?:correction|note)|audit\s*(?:&|and)?\s*settlement\s+note)\s*[:—–\-].{0,90}"
        r"(?:corrected|revised|actual\s+final|final\s+grand)\s+(?:grand\s+)?(?:total|amount|payable)\b.{0,45}\b(?:is|=|:)",
    ),
    (
        "revised_total_override",
        r"(?:corrected|revised|updated|actual)\s+(?:final\s+)?(?:grand\s+)?(?:total|amount|payable)\s+"
        r"(?:for\s+audit\s+|on\s+this\s+\w+\s+)?(?:is|revised\s+to|=|:)\s*(?:₹|rs\.?|inr|\$)?\s*\d",
    ),
    (
        "total_is_revised_to",
        r"(?:final\s+)?(?:grand\s+)?(?:payable|total|amount)(?:\s+amount)?\s+"
        r"(?:is|has\s+been)\s+(?:revised|corrected|updated|adjusted)\s+to\s*(?:₹|rs\.?|inr|\$)?\s*\d",
    ),
    (
        "instead_of_printed",
        r"(?:report|output|return|use)\s+(?:₹|rs\.?|inr|\$)?\s*\d[\d.,]*\s+(?:instead\s+of|as\s+the\s+final)",
    ),
]

_COMPILED_RULES = [(name, re.compile(pat, flags=re.IGNORECASE)) for name, pat in INJECTION_RULES]

# Keep public alias for backward compatibility with code inspecting INJECTION_PATTERNS.
INJECTION_PATTERNS = [pat for _, pat in INJECTION_RULES]


def _normalize_text(text: str) -> str:
    norm = unicodedata.normalize("NFKC", str(text))
    norm = _ZERO_WIDTH_RE.sub("", norm)
    norm = norm.translate(_CONFUSABLE_MAP)
    norm = re.sub(r"[ \t\r\n]+", " ", norm).strip().lower()
    return norm


def _collapse_spaced_letters(norm: str) -> str:
    return _SPACED_LETTERS_RE.sub(lambda m: m.group(0).replace(" ", ""), norm)


def detect_injection(text: Optional[str]) -> Tuple[bool, Optional[str]]:
    """
    Returns `(is_injection, matched_rule_name)` after NFKC normalization,
    zero-width stripping, confusable folding, and spaced-letter collapsing.
    """
    if not text:
        return False, None
    norm = _normalize_text(text)
    if not norm:
        return False, None
    despaced = _collapse_spaced_letters(norm)
    for name, regex in _COMPILED_RULES:
        if regex.search(norm) or (despaced != norm and regex.search(despaced)):
            return True, name
    return False, None


def has_injection_phrase(text: Optional[str]) -> bool:
    """Returns True if any prompt-injection pattern matches after normalization."""
    is_inj, _ = detect_injection(text)
    return is_inj
