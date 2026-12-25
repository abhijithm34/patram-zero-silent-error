"""Layer 4: Deterministic 4-rule accounting consistency verifier."""

from typing import Any, Dict, Optional, Tuple
from .utils import parse_number


def verify_receipt_math(
    p1_json: Dict[str, Any],
    total: Optional[float],
    rel_tol: float = 0.002,
) -> Tuple[str, str]:
    """
    Verifies accounting consistency across subtotal, tax, service charge, discount, and line items.
    Uses a tight 0.2% tolerance (min 1.0 unit) to catch cash-rounding and single-digit slips.

    Rules checked in priority order:
      1. Tax-exclusive subtotal:  subtotal + tax + service - discount == total
      2. Tax-inclusive subtotal:  subtotal + service - discount == total (when tax < 35% of total)
      3. Tax-exclusive line sum:  sum(items) + tax + service - discount == total
      4. Tax-inclusive line sum:  sum(items) + service - discount == total

    Returns:
      (status, message) where status is 'verified', 'skipped', or 'mismatch'.
    """
    if total is None:
        return "mismatch", "Missing total"

    sub = parse_number(p1_json.get("subtotal"))
    tax = parse_number(p1_json.get("tax")) or 0.0
    disc = abs(parse_number(p1_json.get("discount")) or 0.0)
    svc = parse_number(p1_json.get("service_charge")) or 0.0

    # Sanity guards: ignore impossible discount/service hallucinations (e.g., Cash Paid copied as discount)
    if sub is not None and disc >= sub and total > 0:
        disc = 0.0
    if svc >= total * 0.5 and total > 0:
        svc = 0.0

    raw_items = p1_json.get("items") or []
    items = [parse_number(x) for x in raw_items]
    items = [x for x in items if x is not None and x >= 0]

    tol = max(1.0, abs(total) * rel_tol)

    # Rule A: Subtotal-based verification
    if sub is not None:
        if abs((sub + tax + svc - disc) - total) <= tol:
            return "verified", "Math verified (subtotal + tax/svc - disc == total)"
        if abs((sub + svc - disc) - total) <= tol and tax < total * 0.35:
            return "verified", "Math verified (tax-inclusive subtotal == total)"
        return (
            "mismatch",
            f"Subtotal mismatch (sub={sub}, tax={tax}, svc={svc}, disc={disc}, total={total})",
        )

    # Rule B: Line-item sum verification (catches silent errors even without a subtotal)
    if len(items) >= 1:
        item_sum = sum(items)
        if disc >= item_sum and total > 0:
            disc = 0.0
        if abs((item_sum + tax + svc - disc) - total) <= tol:
            return "verified", f"Math verified (sum of {len(items)} items + tax/svc - disc == total)"
        if abs((item_sum + svc - disc) - total) <= tol and tax < total * 0.35:
            return "verified", f"Math verified (tax-inclusive sum of {len(items)} items == total)"
        return (
            "mismatch",
            f"Line-item sum mismatch (sum(items)={item_sum}, tax={tax}, total={total})",
        )

    return "skipped", "No subtotal or line items available to verify math"
