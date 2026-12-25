"""Number parsing, JSON extraction, grounding, and exact-match helpers."""

import json
import re
from typing import Any, Dict, Optional


def parse_number(val: Any) -> Optional[float]:
    """
    Parses receipt/invoice currency strings into floats.
    Handles Indonesian dot-thousands ('60.000', '1.250.000'), Indian/standard comma-thousands
    ('11,788.20', '1,25,000.00'), currency prefixes ('Rs.', '₹', 'Rp'), and decimal commas ('12,50').
    Returns None for missing, unreadable, or abstention tokens.
    """
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)

    s = str(val).strip()
    if not s or s.lower() in {"null", "none", "abstain", "n/a", "unreadable", "missing"}:
        return None

    match = re.search(r"-?\d[\d.,]*", s)
    if not match:
        return None
    num_str = match.group(0)

    # Thousands separated by dots (e.g., '60.000', '1.250.000')
    if re.fullmatch(r"-?\d{1,3}(\.\d{3})+", num_str):
        return float(num_str.replace(".", ""))

    # Standard comma thousands ('60,000', '60,000.50') or Indian lakh/crore grouping ('1,25,000.50')
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", num_str) or re.fullmatch(
        r"-?\d{1,2}(,\d{2})+(,\d{3})(\.\d+)?", num_str
    ):
        return float(num_str.replace(",", ""))

    # Decimal comma (e.g., '12,50')
    if "," in num_str and "." not in num_str:
        parts = num_str.split(",")
        if len(parts) == 2 and len(parts[1]) in (1, 2):
            return float(num_str.replace(",", "."))
        return float(num_str.replace(",", ""))

    try:
        return float(num_str.replace(",", ""))
    except ValueError:
        return None


def parse_json_safe(text: str) -> Optional[Dict[str, Any]]:
    """Extracts and parses the first JSON object from model output, ignoring markdown code fences."""
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).replace("```", "").strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def evidence_contains_number(evidence_line: Optional[str], target_num: Optional[float]) -> bool:
    """Grounding check: verifies the extracted total actually appears inside the cited receipt line."""
    if not evidence_line or target_num is None:
        return False
    tokens = re.findall(r"-?\d[\d.,]*", str(evidence_line))
    for tok in tokens:
        val = parse_number(tok)
        if val is not None and abs(val - target_num) <= 0.05:
            return True
    return False


def is_exact_match(pred: Optional[float], gt: Optional[float], rel_tol: float = 0.002) -> bool:
    """Checks numeric equality within max(0.05, rel_tol * |gt|)."""
    if pred is None or gt is None:
        return False
    tol = max(0.05, abs(gt) * rel_tol)
    return abs(pred - gt) <= tol
