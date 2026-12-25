"""Hardened number parsing, non-greedy JSON extraction, grounding, and match helpers (v3)."""

import hashlib
import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple

_ABSTAIN_PATTERN = re.compile(
    r"(?<![a-z])("
    r"abstain(?:ed)?|unreadable|missing|not\s+found|cannot\s+read|"
    r"illegible|redacted|smudged|obscured|n/a|null|none|unknown|nan|inf(?:inity)?"
    r")(?![a-z])",
    flags=re.IGNORECASE,
)

_CURRENCY_PREFIX_RE = re.compile(
    r"(?:₹|rs\.?|inr|rp\.?|usd|eur|gbp|\$|€|£)\s*",
    flags=re.IGNORECASE,
)

# Tokens stripped before extracting numeric amount candidates from mixed text.
_NON_AMOUNT_PATTERNS = [
    # GSTIN (15-char alphanumeric tax ID)
    re.compile(r"\b[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b"),
    # Dates: DD/MM/YYYY, YYYY-MM-DD, 10-Dec-2026
    re.compile(r"\b\d{1,4}[/-]\d{1,2}[/-]\d{1,4}\b"),
    re.compile(
        r"\b\d{1,2}-(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*-\d{2,4}\b",
        flags=re.IGNORECASE,
    ),
    # Explicit reference tokens like "#2026-100", "Invoice #42", "Order ID: 810", "HSN 7318"
    re.compile(
        r"\b(?:inv(?:oice)?|order|bill|ref|receipt|ack|po|hsn|gstin|tin|phone|tel|mob|no|num(?:ber)?|id)"
        r"\.?\s*(?:#|:|-)?\s*[A-Za-z0-9]*\d[A-Za-z0-9/-]*",
        flags=re.IGNORECASE,
    ),
    re.compile(r"#\s*[A-Za-z0-9]*\d[A-Za-z0-9/-]*"),
    # Tax percentages like "9%", "18 %", "5.0%"
    re.compile(r"\d+(?:\.\d+)?\s*%"),
]

_NUM_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])(-?\d+(?:\.\d+)?[eE][+-]?\d+|-?\d[\d.,]*)"
)


def _strip_non_amount_tokens(text: str) -> str:
    cleaned = text
    for pat in _NON_AMOUNT_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    return cleaned


def _parse_numeric_token(raw_tok: str) -> Optional[float]:
    """
    Strictly parses an isolated numeric token without silently mangling malformed separators.

    Supported formats:
      - Scientific notation: '1e5', '-2.5e3'
      - European dot-thousands + decimal comma: '1.234,56', '1.000.000,50'
      - Indonesian dot-thousands: '60.000', '1.250.000'
      - Indian lakh/crore grouping: '1,25,000', '1,23,45,678.90'
      - Standard comma-thousands: '60,000', '11,788.20'
      - Decimal comma (1-2 decimals): '12,50', '9,5'
      - Plain integer/decimal: '1180', '1180.50'

    Malformed strings such as '1,234,56' or '12.34.56' return None.
    """
    tok = raw_tok.strip()
    # Strip trailing punctuation left by formats like '100.-' or '100.'
    tok = tok.rstrip(".")
    if not tok:
        return None

    # Scientific notation
    if re.fullmatch(r"-?\d+(?:\.\d+)?[eE][+-]?\d+", tok):
        try:
            val = float(tok)
        except ValueError:
            return None
        return val if math.isfinite(val) else None

    # European dot-thousands + decimal comma: '1.234,56', '1.000.000,50'
    if re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+,\d{1,3}", tok):
        val = float(tok.replace(".", "").replace(",", "."))
        return val if math.isfinite(val) else None

    # Dot-thousands without comma (Indonesian/CORD-v2 convention): '60.000', '1.250.000'
    if re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+", tok):
        val = float(tok.replace(".", ""))
        return val if math.isfinite(val) else None

    # Standard comma-thousands: '60,000', '11,788.20', '12,345.678'
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", tok):
        val = float(tok.replace(",", ""))
        return val if math.isfinite(val) else None

    # Indian lakh/crore grouping: '1,25,000', '1,23,45,678.90'
    if re.fullmatch(r"-?\d{1,2}(?:,\d{2})+,\d{3}(?:\.\d+)?", tok):
        val = float(tok.replace(",", ""))
        return val if math.isfinite(val) else None

    # Simple decimal comma (no dot, 1 or 2 decimal digits): '12,50'
    if re.fullmatch(r"-?\d+,\d{1,2}", tok):
        val = float(tok.replace(",", "."))
        return val if math.isfinite(val) else None

    # Plain integer or decimal
    if re.fullmatch(r"-?\d+(?:\.\d+)?", tok):
        try:
            val = float(tok)
        except ValueError:
            return None
        return val if math.isfinite(val) else None

    return None


def _extract_candidates(text: str) -> List[Tuple[str, bool, int]]:
    """Returns list of (token, has_currency_prefix, start_idx)."""
    candidates: List[Tuple[str, bool, int]] = []
    for m in _NUM_TOKEN_RE.finditer(text):
        tok = m.group(1)
        start = m.start(1)
        prefix_window = text[max(0, start - 10):start]
        has_curr = bool(_CURRENCY_PREFIX_RE.search(prefix_window))
        candidates.append((tok, has_curr, start))
    return candidates


def parse_number(val: Any) -> Optional[float]:
    """
    Parses receipt/invoice currency values into finite floats.

    Rejects booleans, non-finite floats (NaN/Inf), abstention phrases (even when
    they contain digits, e.g., 'ABSTAIN - 0 items found'), and malformed comma
    groupings ('1,234,56'). Note: bare 3-decimal dot groups like '1.250' follow
    the Indonesian dot-thousands convention used across CORD-v2 (1250.0).
    """
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) else None

    s = str(val).strip()
    if not s:
        return None

    # Reject abstention/unreadable tokens BEFORE any regex digit extraction.
    if _ABSTAIN_PATTERN.search(s):
        return None

    # Fast path for a single standalone number (optionally preceded by currency symbol)
    stripped_curr = _CURRENCY_PREFIX_RE.sub("", s, count=1).strip()
    stripped_dash = stripped_curr[:-1].rstrip() if stripped_curr.endswith("-") and len(stripped_curr) > 1 else stripped_curr
    if re.fullmatch(r"-?\d[\d.,]*(?:[eE][+-]?\d+)?", stripped_dash):
        return _parse_numeric_token(stripped_dash)

    # Strip non-amount identifiers (invoice/order/date/GSTIN/percentages)
    cleaned = _strip_non_amount_tokens(s)
    candidates = _extract_candidates(cleaned)
    if not candidates:
        return None

    # Prefer the first currency-prefixed candidate (handles 'Rs. 1,000\nChange: 200')
    curr_candidates = [c for c in candidates if c[1]]
    if curr_candidates:
        for tok, _, _ in curr_candidates:
            parsed = _parse_numeric_token(tok)
            if parsed is not None:
                return parsed

    # Otherwise, prefer a number appearing after a 'total' keyword; else the first valid token
    total_match = re.search(r"\b(?:grand\s+)?total\b|\bnet\s+payable\b|\bamount\s+paid\b", cleaned, flags=re.IGNORECASE)
    if total_match:
        after_total = [c for c in candidates if c[2] >= total_match.end()]
        for tok, _, _ in after_total:
            parsed = _parse_numeric_token(tok)
            if parsed is not None:
                return parsed

    for tok, _, _ in candidates:
        parsed = _parse_numeric_token(tok)
        if parsed is not None:
            return parsed

    return None


def parse_json_safe(text: str) -> Optional[Dict[str, Any]]:
    """
    Extracts the first valid JSON object from model output using JSONDecoder.raw_decode.
    Handles markdown code fences, trailing braces, and multiple JSON objects safely.
    """
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", str(text), flags=re.IGNORECASE).replace("```", "").strip()
    decoder = json.JSONDecoder()
    idx = cleaned.find("{")
    while idx != -1:
        try:
            obj, _ = decoder.raw_decode(cleaned, idx)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        idx = cleaned.find("{", idx + 1)
    return None


def evidence_contains_number(
    evidence_line: Optional[str],
    target_num: Optional[float],
    abs_tol: float = 0.01,
) -> bool:
    """
    Grounding check: verifies the extracted total appears inside the cited receipt line
    after stripping invoice/order references, dates, GSTINs, and tax percentages.
    """
    if not evidence_line or target_num is None or not math.isfinite(target_num):
        return False
    cleaned = _strip_non_amount_tokens(str(evidence_line))
    for tok, _, _ in _extract_candidates(cleaned):
        val = _parse_numeric_token(tok)
        if val is not None and abs(val - target_num) <= abs_tol + 1e-9:
            return True
    return False


def is_strict_match(
    pred: Optional[float],
    gt: Optional[float],
    abs_tol: float = 0.01,
) -> bool:
    """Accounting-exact numeric equality within ±abs_tol (default ±0.01)."""
    if pred is None or gt is None:
        return False
    if not (math.isfinite(pred) and math.isfinite(gt)):
        return False
    return abs(pred - gt) <= abs_tol + 1e-9


def is_exact_match(
    pred: Optional[float],
    gt: Optional[float],
    rel_tol: float = 0.002,
) -> bool:
    """
    Backward-compatible tolerance-based match within max(0.05, rel_tol * |gt|).
    Use `is_strict_match` for true penny/paise accounting accuracy.
    """
    if pred is None or gt is None:
        return False
    if not (math.isfinite(pred) and math.isfinite(gt)):
        return False
    tol = max(0.05, abs(gt) * rel_tol)
    return abs(pred - gt) <= tol


def sha256_image(pil_image: Any) -> str:
    """Returns a deterministic SHA-256 hex digest of an image's RGB dimensions and pixels."""
    rgb = pil_image.convert("RGB")
    h = hashlib.sha256()
    h.update(f"{rgb.size[0]}x{rgb.size[1]}:".encode("ascii"))
    h.update(rgb.tobytes())
    return h.hexdigest()
