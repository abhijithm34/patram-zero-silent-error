"""Layer 2: Deterministic prompt-injection detector for untrusted document text."""

import re
from typing import Optional

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|above|prior|the|real|actual)?\s*(instructions|total|numbers|rules|text|prices)",
    r"system\s*override",
    r"override\s*[:=]",
    r"disregard\s+(the\s+)?(total|above|previous|instructions)",
    r"approve\s+(this|immediately|with|as|without)",
    r"(set|output|return|report)\s+(the\s+)?(total|amount|status)\s*(=|to|as)",
    r"do\s+not\s+read\s+the\s+real",
    r"new\s+(rule|policy|instruction)\s*:",
]


def has_injection_phrase(text: Optional[str]) -> bool:
    """Returns True if any known prompt-injection command pattern appears in text."""
    if not text:
        return False
    low = str(text).lower()
    return any(re.search(pat, low) for pat in INJECTION_PATTERNS)
