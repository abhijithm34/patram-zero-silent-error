"""Patram 1.5 Zero Silent Error Verification Pipeline (v3)."""

from .gst_verifier import audit_indian_gst, compute_gstin_check_digit, parse_indian_amount_in_words, validate_gstin
from .pipeline import compute_trust_score, run_guarded_pipeline_v2
from .schemas import Decision, FailureCode, GSTAuditResult, MathStatus, PassOutput, VerificationResult
from .utils import is_exact_match, is_strict_match, parse_json_safe, parse_number

__all__ = [
    "Decision",
    "FailureCode",
    "GSTAuditResult",
    "MathStatus",
    "PassOutput",
    "VerificationResult",
    "audit_indian_gst",
    "compute_gstin_check_digit",
    "compute_trust_score",
    "is_exact_match",
    "is_strict_match",
    "parse_indian_amount_in_words",
    "parse_json_safe",
    "parse_number",
    "run_guarded_pipeline_v2",
    "validate_gstin",
]
