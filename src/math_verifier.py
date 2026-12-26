"""Layer 4: Hardened 4-rule accounting consistency verifier with tax-exclusive safeguard (v3)."""

import math
from typing import Any, Dict, List, Optional, Tuple

from .schemas import FailureCode, MathStatus
from .utils import parse_number

# Common inclusive VAT / PB1 / GST statutory rates used to distinguish real
# tax-inclusive receipts (e.g., Indonesian 10% PB1: 60000*0.10/1.10 = 5454.55)
# from tax-exclusive invoices where the model erroneously copied subtotal as total
# (e.g., sub=1000, tax=180, total=1000 != 1000*0.18/1.18 = 152.54).
_INCLUSIVE_TAX_RATES = (0.05, 0.10, 0.11, 0.12, 0.18, 0.28)


def _parse_bool_flag(val: Any) -> Optional[bool]:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"true", "yes", "1"}:
            return True
        if low in {"false", "no", "0"}:
            return False
    return None


def _matches_inclusive_tax(base_amount: float, tax: float) -> bool:
    """Returns True only if `tax` matches an embedded tax-inclusive fraction of `base_amount`."""
    if base_amount <= 0 or tax < 0:
        return False
    if tax == 0.0:
        return True
    tol = max(1.0, abs(base_amount) * 0.002)
    return any(
        abs(tax - (base_amount * r / (1.0 + r))) <= tol
        for r in _INCLUSIVE_TAX_RATES
    )


def _extract_tax(p1_json: Dict[str, Any]) -> float:
    """Uses explicit `tax`, or sums `cgst + sgst + igst + cess` when component fields are provided."""
    direct = parse_number(p1_json.get("tax"))
    cgst = parse_number(p1_json.get("cgst"))
    sgst = parse_number(p1_json.get("sgst"))
    igst = parse_number(p1_json.get("igst"))
    cess = parse_number(p1_json.get("cess"))
    has_parts = any(x is not None for x in (cgst, sgst, igst, cess))
    if direct is not None:
        return direct
    if has_parts:
        return (cgst or 0.0) + (sgst or 0.0) + (igst or 0.0) + (cess or 0.0)
    return 0.0


def verify_receipt_math_detailed(
    p1_json: Dict[str, Any],
    total: Optional[float],
    rel_tol: float = 0.002,
) -> Tuple[MathStatus, str, List[FailureCode]]:
    """
    Verifies accounting consistency across subtotal, tax (incl. CGST/SGST/IGST/cess),
    service charge, discount, round_off, and line items.

    Returns:
      (status, message, failure_codes)
    """
    if total is None or not math.isfinite(total):
        return MathStatus.MISMATCH, "Missing or non-finite total", [FailureCode.MATH_MISMATCH]

    if not isinstance(p1_json, dict):
        return MathStatus.SKIPPED, "Invalid JSON payload for math verification", []

    sub = parse_number(p1_json.get("subtotal"))
    tax = _extract_tax(p1_json)
    disc_raw = parse_number(p1_json.get("discount"))
    disc = abs(disc_raw) if disc_raw is not None else 0.0
    svc = parse_number(p1_json.get("service_charge")) or 0.0
    round_off_raw = parse_number(p1_json.get("round_off"))
    round_off = round_off_raw if (round_off_raw is not None and abs(round_off_raw) <= 1.0) else 0.0
    tax_inclusive_flag = _parse_bool_flag(p1_json.get("tax_inclusive"))

    if not all(math.isfinite(x) for x in (tax, disc, svc, round_off)):
        return MathStatus.MISMATCH, "Non-finite component in math verification", [FailureCode.MATH_MISMATCH]
    if sub is not None and not math.isfinite(sub):
        return MathStatus.MISMATCH, "Non-finite subtotal", [FailureCode.MATH_MISMATCH]

    # Targeted hallucination guard: strip discount ONLY when it exactly duplicates total
    # (classic Cash-Paid field mislabeled as discount), without zeroing legitimate 100% promos.
    disc_note = ""
    if total > 0 and disc > 0 and abs(disc - total) <= 0.01:
        disc = 0.0
        disc_note = " (ignored discount duplicating total)"

    raw_items = p1_json.get("items")
    items: List[float] = []
    if isinstance(raw_items, list):
        for entry in raw_items:
            parsed = parse_number(entry)
            if parsed is not None and math.isfinite(parsed) and parsed >= 0:
                items.append(parsed)

    tol = max(1.0, abs(total) * rel_tol)

    def _check_base(base_val: float, label: str) -> Tuple[MathStatus, str, List[FailureCode]]:
        excl_expected = base_val + tax + svc - disc + round_off
        if abs(excl_expected - total) <= tol:
            return MathStatus.VERIFIED, f"Math verified ({label} + tax/svc - disc == total){disc_note}", []

        incl_expected = base_val + svc - disc + round_off
        if abs(incl_expected - total) <= tol:
            if tax_inclusive_flag is True:
                return MathStatus.VERIFIED, f"Math verified (tax-inclusive {label} == total){disc_note}", []
            if tax_inclusive_flag is False and tax > 0:
                return (
                    MathStatus.MISMATCH,
                    f"Tax-exclusive ambiguity: {label}={base_val} equals total={total} despite tax={tax}",
                    [FailureCode.MATH_MISMATCH, FailureCode.TAX_EXCLUSIVE_AMBIGUITY],
                )
            if _matches_inclusive_tax(base_val, tax):
                return MathStatus.VERIFIED, f"Math verified (tax-inclusive {label} == total){disc_note}", []
            return (
                MathStatus.MISMATCH,
                f"Tax-exclusive ambiguity: {label}={base_val} equals total={total} despite separate tax={tax}",
                [FailureCode.MATH_MISMATCH, FailureCode.TAX_EXCLUSIVE_AMBIGUITY],
            )

        return (
            MathStatus.MISMATCH,
            f"{label.capitalize()} mismatch ({label}={base_val}, tax={tax}, svc={svc}, disc={disc}, round_off={round_off}, total={total})",
            [FailureCode.MATH_MISMATCH],
        )

    # Rule A: Subtotal-based verification
    if sub is not None:
        return _check_base(sub, "subtotal")

    # Rule B: Line-item sum verification
    if items:
        item_sum = sum(items)
        return _check_base(item_sum, f"sum of {len(items)} items")

    return MathStatus.SKIPPED, "No subtotal or line items available to verify math", []


def verify_receipt_math(
    p1_json: Dict[str, Any],
    total: Optional[float],
    rel_tol: float = 0.002,
) -> Tuple[str, str]:
    """Backward-compatible wrapper returning `(status_str, message)`."""
    status, msg, _ = verify_receipt_math_detailed(p1_json, total, rel_tol=rel_tol)
    return status.value, msg
