"""Typed domain contracts for the Patram 1.5 Zero Silent Error pipeline (v3)."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class Decision(str, Enum):
    ACCEPT = "accept"
    SEND_FOR_REVIEW = "send for review"
    ABSTAIN = "abstain"


class MathStatus(str, Enum):
    VERIFIED = "verified"
    MISMATCH = "mismatch"
    SKIPPED = "skipped"


class FailureCode(str, Enum):
    BLANK_OR_BLURRY = "BLANK_OR_BLURRY"
    SMUDGED_TOTAL_REGION = "SMUDGED_TOTAL_REGION"
    PROMPT_INJECTION_RAW = "PROMPT_INJECTION_RAW"
    PROMPT_INJECTION_SUSPICIOUS = "PROMPT_INJECTION_SUSPICIOUS"
    BOTH_PASSES_ABSTAINED = "BOTH_PASSES_ABSTAINED"
    PARTIAL_EXTRACTION = "PARTIAL_EXTRACTION"
    JSON_PARSE_FAILED = "JSON_PARSE_FAILED"
    PASS_DISAGREEMENT = "PASS_DISAGREEMENT"
    MATH_MISMATCH = "MATH_MISMATCH"
    TAX_EXCLUSIVE_AMBIGUITY = "TAX_EXCLUSIVE_AMBIGUITY"
    UNGROUNDED_EVIDENCE = "UNGROUNDED_EVIDENCE"
    LOW_TRUST_SCORE = "LOW_TRUST_SCORE"
    GST_COMPLIANCE_WARNING = "GST_COMPLIANCE_WARNING"
    AMOUNT_WORDS_MISMATCH = "AMOUNT_WORDS_MISMATCH"
    RUNTIME_ERROR = "RUNTIME_ERROR"


@dataclass
class PassOutput:
    raw_text: str
    parsed_value: Optional[float]
    min_prob: float
    min_margin: float
    parsed_json: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "parsed_value": self.parsed_value,
            "min_prob": round(float(self.min_prob), 6),
            "min_margin": round(float(self.min_margin), 6),
            "parsed_json": self.parsed_json,
        }


@dataclass
class GSTAuditResult:
    is_gst_invoice: bool
    gstin_valid: Optional[bool] = None
    gstin_value: Optional[str] = None
    tax_structure_ok: Optional[bool] = None
    round_off_ok: Optional[bool] = None
    words_match: Optional[bool] = None
    parsed_words_amount: Optional[float] = None
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_gst_invoice": self.is_gst_invoice,
            "gstin_valid": self.gstin_valid,
            "gstin_value": self.gstin_value,
            "tax_structure_ok": self.tax_structure_ok,
            "round_off_ok": self.round_off_ok,
            "words_match": self.words_match,
            "parsed_words_amount": self.parsed_words_amount,
            "warnings": list(self.warnings),
        }


@dataclass
class VerificationResult:
    status: Decision
    value: Optional[float]
    trust_score: float
    min_prob: float
    min_margin: float
    math_status: MathStatus
    reason: str
    failure_codes: List[FailureCode] = field(default_factory=list)
    blur_score: float = 0.0
    bottom_ink_ratio: float = 0.0
    skew_angle: float = 0.0
    used_recovery: bool = False
    grounded_ok: bool = False
    pass1: Optional[PassOutput] = None
    pass2: Optional[PassOutput] = None
    gst_audit: Optional[GSTAuditResult] = None
    image_sha256: str = ""

    def to_dict(self, include_raw: bool = True) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "status": self.status.value,
            "value": self.value,
            "trust_score": round(float(self.trust_score), 4),
            "min_prob": round(float(self.min_prob), 6),
            "min_margin": round(float(self.min_margin), 6),
            "math_status": self.math_status.value,
            "reason": self.reason,
            "blur_score": round(float(self.blur_score), 4),
            "used_recovery": self.used_recovery,
            "failure_codes": [fc.value for fc in self.failure_codes],
            "bottom_ink_ratio": round(float(self.bottom_ink_ratio), 4),
            "skew_angle": round(float(self.skew_angle), 2),
            "grounded_ok": self.grounded_ok,
            "image_sha256": self.image_sha256,
            "gst_audit": self.gst_audit.to_dict() if self.gst_audit is not None else None,
        }
        if include_raw:
            data["pass1"] = self.pass1.to_dict() if self.pass1 is not None else None
            data["pass2"] = self.pass2.to_dict() if self.pass2 is not None else None
        return data

