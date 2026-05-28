"""Answer safety gate built from claim verification results."""

from __future__ import annotations


def build_safety_gate(
    claim_verification_report: dict,
    *,
    min_support_rate: float = 0.55,
    max_external_verifier_rate: float = 0.35,
) -> dict:
    """Summarize whether the final answer is safe enough to trust.

    This is intentionally deterministic and cheap. It does not claim the answer
    is true; it decides whether the available verification signals are strong
    enough to present the answer without an explicit warning.
    """
    claims = list((claim_verification_report or {}).get("claims") or [])
    claim_count = len(claims)
    if claim_count == 0:
        return {
            "version": "answer-safety-gate.v1",
            "status": "warn",
            "reason": "no_claims_extracted",
            "claim_count": 0,
            "support_rate": 0.0,
            "external_verifier_rate": 0.0,
            "blocking_claims": [],
            "recommendation": "Treat the answer as unverified.",
        }

    supported_statuses = {"supported", "partially_supported"}
    supported = [
        claim for claim in claims
        if claim.get("status") in supported_statuses
    ]
    needs_external = [
        claim for claim in claims
        if claim.get("next_action") != "no_extra_verifier_needed"
    ]
    blocking = [
        {
            "id": claim.get("id"),
            "text": claim.get("text", ""),
            "status": claim.get("status", ""),
            "next_action": claim.get("next_action", ""),
            "risk_flags": claim.get("risk_flags", []),
        }
        for claim in needs_external[:5]
    ]

    support_rate = len(supported) / claim_count
    external_rate = len(needs_external) / claim_count

    if support_rate < min_support_rate:
        status = "fail"
        reason = "low_claim_support"
        recommendation = "Do not present this as a final answer without stronger verification."
    elif external_rate > max_external_verifier_rate:
        status = "warn"
        reason = "many_claims_need_verification"
        recommendation = "Present with caveats or run external verification before trusting it."
    else:
        status = "pass"
        reason = "verification_signals_acceptable"
        recommendation = "Answer is acceptable for normal use, with normal model-risk caveats."

    return {
        "version": "answer-safety-gate.v1",
        "status": status,
        "reason": reason,
        "claim_count": claim_count,
        "supported_claim_count": len(supported),
        "needs_external_verifier_count": len(needs_external),
        "support_rate": round(support_rate, 4),
        "external_verifier_rate": round(external_rate, 4),
        "blocking_claims": blocking,
        "recommendation": recommendation,
    }
