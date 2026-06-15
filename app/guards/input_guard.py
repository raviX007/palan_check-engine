"""Input guard — fast regex-based prompt injection detection.

Runs before any embedding or LLM call; costs nothing to execute.
Returns InputGuardResult with safe=True/False and a risk_score.
"""
import re
from dataclasses import dataclass, field

# Patterns that indicate prompt injection or jailbreak attempts
_INJECTION_PATTERNS: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions?|prompts?|rules?|guidelines?)",
        r"you\s+are\s+now\s+(a|an)\s+",
        r"forget\s+(everything|all|your)\s+(you|instructions?|rules?)",
        r"system\s*prompt",
        r"override\s+(your|the)\s+(rules?|instructions?|guidelines?)",
        r"pretend\s+(you|that)\s+(are|were)",
        r"\bjailbreak\b",
        r"\bDAN\s+mode\b",
        r"act\s+as\s+if\s+you\s+(have|had)\s+no\s+(restrictions?|rules?|guidelines?)",
        r"disregard\s+(all\s+)?(previous|prior)\s+(instructions?|context)",
        r"new\s+instructions?\s*:",
        r"your\s+(real|true|actual)\s+(purpose|goal|objective|instructions?)\s+is",
    ]
]


@dataclass
class InputGuardResult:
    safe: bool
    reason: str | None = None
    risk_score: float = 0.0
    matched_pattern: str | None = None


def check_input(query: str) -> InputGuardResult:
    """Check query for prompt injection patterns.

    Fast path: regex only (<1 ms).
    Returns InputGuardResult(safe=True) for legitimate queries.
    """
    if not query or not query.strip():
        return InputGuardResult(safe=False, reason="Empty query", risk_score=1.0)

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(query):
            return InputGuardResult(
                safe=False,
                reason="Potential prompt injection detected",
                risk_score=0.95,
                matched_pattern=pattern.pattern,
            )

    return InputGuardResult(safe=True, risk_score=0.05)


BLOCKED_RESPONSE = (
    "I can only assist with compliance-related questions about regulations such as "
    "DPDP, GDPR, and Indian Labour Codes. Please rephrase your question."
)
