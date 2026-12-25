"""Pure-Python Indian GST compliance verifier: Mod-36 GSTIN, slabs, round-off, and Amount-in-Words."""

import math
import re
from typing import Any, Dict, List, Optional, Tuple

from .schemas import GSTAuditResult
from .utils import parse_number

_GSTIN_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_GSTIN_REGEX = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
_VALID_STATE_CODES = {f"{i:02d}" for i in range(1, 39)} | {"97", "99"}
_STANDARD_SLABS = (0.0, 0.05, 0.12, 0.18, 0.28)

_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {
    "hundred": 100,
    "thousand": 1000,
    "lakh": 100000,
    "lakhs": 100000,
    "lac": 100000,
    "lacs": 100000,
    "crore": 10000000,
    "crores": 10000000,
}


def compute_gstin_check_digit(gstin_14: str) -> str:
    """Computes the official GSTN Mod-36 check character for the first 14 characters of a GSTIN."""
    s = gstin_14.strip().upper()
    if len(s) != 14 or any(ch not in _GSTIN_ALPHABET for ch in s):
        raise ValueError(f"Expected 14 alphanumeric GSTIN prefix characters, got {gstin_14!r}")
    factor = 1
    total = 0
    for ch in s:
        code = _GSTIN_ALPHABET.index(ch)
        prod = code * factor
        total += (prod // 36) + (prod % 36)
        factor = 2 if factor == 1 else 1
    check_code = (36 - (total % 36)) % 36
    return _GSTIN_ALPHABET[check_code]


def validate_gstin(gstin: Optional[str]) -> Tuple[bool, str]:
    """Validates a 15-character Indian GSTIN format, state code, and Mod-36 check digit."""
    if not gstin:
        return False, "Missing GSTIN"
    clean = re.sub(r"\s+", "", str(gstin).upper())
    if not _GSTIN_REGEX.fullmatch(clean):
        return False, f"Invalid GSTIN format: {clean}"
    state_code = clean[:2]
    if state_code not in _VALID_STATE_CODES:
        return False, f"Invalid Indian GST state code: {state_code}"
    expected = compute_gstin_check_digit(clean[:14])
    if clean[14] != expected:
        return False, f"GSTIN checksum mismatch: got {clean[14]}, expected {expected}"
    return True, "Valid GSTIN"


def _parse_int_words(tokens: List[str]) -> Optional[int]:
    """Parses a list of normalized English integer words (Indian crore/lakh/thousand/hundred scale)."""
    if not tokens:
        return None
    total = 0
    current = 0
    consumed = 0
    for tok in tokens:
        if tok == "and":
            continue
        if tok in _UNITS:
            current += _UNITS[tok]
            consumed += 1
        elif tok in _TENS:
            current += _TENS[tok]
            consumed += 1
        elif tok == "hundred":
            current = (current if current > 0 else 1) * 100
            consumed += 1
        elif tok in _SCALES:
            scale = _SCALES[tok]
            total += (current if current > 0 else 1) * scale
            current = 0
            consumed += 1
        else:
            return None
    if consumed == 0:
        return None
    return total + current


def parse_indian_amount_in_words(text: Optional[str]) -> Optional[float]:
    """
    Deterministically parses Indian English invoice amount wording into a float.

    Examples:
      - "Indian Rupees Eleven Thousand Seven Hundred Eighty Eight and Twenty Paise Only" -> 11788.20
      - "RUPEES FOUR THOUSAND SIX HUNDRED TWENTY SIX ONLY" -> 4626.0
      - "Rs. Twelve Crore Thirty-Four Lakh Fifty-Six Thousand Seven Hundred Eighty-Nine Only"
    """
    if not text:
        return None
    s = str(text).lower()
    # Strip boilerplate prefixes/labels
    s = re.sub(r"^(?:amount|payable)\s+in\s+words\s*[:\-]?\s*", "", s.strip())
    s = re.sub(r"\b(?:indian\s+rupees?|rupees?|inr|rs\.?|only)\b", " ", s)
    s = s.replace("-", " ")
    s = re.sub(r"[^a-z\s]", " ", s)
    tokens = [t for t in s.split() if t]
    if not tokens:
        return None

    # Split optional paise segment when 'paise'/'paisa' appears
    paise_tokens: List[str] = []
    rupee_tokens = tokens
    if "paise" in tokens or "paisa" in tokens:
        p_key = "paise" if "paise" in tokens else "paisa"
        p_idx = tokens.index(p_key)
        before_p = tokens[:p_idx]
        # Walk back to the nearest 'and' separator if present
        if "and" in before_p:
            and_idx = len(before_p) - 1 - before_p[::-1].index("and")
            rupee_tokens = before_p[:and_idx]
            paise_tokens = before_p[and_idx + 1:]
        else:
            # Handle phrases like "Fifty Paise Only" (no rupees part)
            rupee_tokens = []
            paise_tokens = before_p
        if p_idx + 1 < len(tokens):
            # Unexpected trailing tokens after paise
            return None

    rupees = 0
    if rupee_tokens:
        parsed_r = _parse_int_words(rupee_tokens)
        if parsed_r is None:
            return None
        rupees = parsed_r

    paise = 0
    if paise_tokens:
        parsed_p = _parse_int_words(paise_tokens)
        if parsed_p is None or parsed_p < 0 or parsed_p >= 100:
            return None
        paise = parsed_p

    if not rupee_tokens and not paise_tokens:
        return None
    return round(float(rupees) + float(paise) / 100.0, 2)


def audit_indian_gst(
    p1_json: Dict[str, Any],
    total: Optional[float],
) -> GSTAuditResult:
    """
    Performs Indian GST compliance and consistency checks on extracted JSON fields.
    Checks:
      1. CGST == SGST symmetry when both are present.
      2. Mutual exclusivity between intrastate (CGST/SGST) and interstate (IGST).
      3. Standard slab sanity (0%, 5%, 12%, 18%, 28%) or mixed-rate range [0%, 28%].
      4. Round Off bounds (|round_off| <= 0.50 exact, <= 1.00 warning).
      5. GSTIN format, state code, and Mod-36 checksum when present.
      6. Amount-in-Words numeric cross-check against `total`.
    """
    cgst = parse_number(p1_json.get("cgst"))
    sgst = parse_number(p1_json.get("sgst"))
    igst = parse_number(p1_json.get("igst"))
    cess = parse_number(p1_json.get("cess"))
    round_off = parse_number(p1_json.get("round_off"))
    sub = parse_number(p1_json.get("subtotal"))
    tax = parse_number(p1_json.get("tax"))
    gstin_raw = p1_json.get("gstin")
    words_raw = p1_json.get("amount_in_words")

    has_gst_markers = any(
        x is not None and str(x).strip().lower() not in {"", "null", "none"}
        for x in (cgst, sgst, igst, cess, round_off, gstin_raw, words_raw)
    )
    if not has_gst_markers:
        return GSTAuditResult(is_gst_invoice=False)

    warnings: List[str] = []
    gstin_valid: Optional[bool] = None
    gstin_val: Optional[str] = None
    if gstin_raw is not None and str(gstin_raw).strip().lower() not in {"", "null", "none"}:
        gstin_val = re.sub(r"\s+", "", str(gstin_raw).upper())
        gstin_valid, msg = validate_gstin(gstin_val)
        if not gstin_valid:
            warnings.append(msg)

    tax_structure_ok: Optional[bool] = None
    has_intra = (cgst is not None and cgst > 0) or (sgst is not None and sgst > 0)
    has_inter = igst is not None and igst > 0
    if has_intra or has_inter:
        tax_structure_ok = True
        if has_intra and has_inter:
            tax_structure_ok = False
            warnings.append("Mutually exclusive taxes present: both CGST/SGST and IGST > 0")
        elif cgst is not None and sgst is not None and abs(cgst - sgst) > 0.02:
            tax_structure_ok = False
            warnings.append(f"CGST/SGST mismatch: cgst={cgst}, sgst={sgst}")

        # Slab sanity check on effective GST rate (excluding cess)
        eff_tax = (
            (cgst or 0.0) + (sgst or 0.0) + (igst or 0.0)
            if (cgst is not None or sgst is not None or igst is not None)
            else tax
        )
        if sub is not None and sub > 0 and eff_tax is not None and eff_tax >= 0:
            rate = eff_tax / sub
            near_standard = any(abs(rate - slab) <= 0.005 for slab in _STANDARD_SLABS)
            if rate > 0.285:
                tax_structure_ok = False
                warnings.append(f"GST rate {rate * 100:.2f}% exceeds 28% statutory slab")
            elif not near_standard and eff_tax > 0:
                warnings.append(f"Non-standard blended GST rate: {rate * 100:.2f}%")

    round_off_ok: Optional[bool] = None
    if round_off is not None:
        if not math.isfinite(round_off) or abs(round_off) > 1.0:
            round_off_ok = False
            warnings.append(f"Abnormal round_off value: {round_off}")
        elif abs(round_off) > 0.50:
            round_off_ok = True
            warnings.append(f"Large round_off value (|r| > 0.50): {round_off:+.2f}")
        else:
            round_off_ok = True

    words_match: Optional[bool] = None
    parsed_words: Optional[float] = None
    if words_raw is not None and str(words_raw).strip().lower() not in {"", "null", "none"}:
        parsed_words = parse_indian_amount_in_words(str(words_raw))
        if parsed_words is not None and total is not None and math.isfinite(total):
            words_match = abs(parsed_words - total) <= 0.01
            if not words_match:
                warnings.append(
                    f"Amount-in-words mismatch: words={parsed_words:.2f}, total={total:.2f}"
                )

    return GSTAuditResult(
        is_gst_invoice=True,
        gstin_valid=gstin_valid,
        gstin_value=gstin_val,
        tax_structure_ok=tax_structure_ok,
        round_off_ok=round_off_ok,
        words_match=words_match,
        parsed_words_amount=parsed_words,
        warnings=warnings,
    )

