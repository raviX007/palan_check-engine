"""
G-Eval metric: Multi-Tenant Differentiation

The killer feature of RegulationCheck: same question, different company profile = different answer.
A generic answer that ignores company-specific attributes scores 0.
"""

from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams

multi_tenant_reasoning = GEval(
    name="Multi-Tenant Differentiation",
    criteria=(
        "Given the SAME compliance question asked for a SPECIFIC company, "
        "evaluate whether the response is meaningfully tailored to that company's profile. "
        "The response must NOT be generic — it must reference specific company attributes "
        "(employee count, data types processed, jurisdiction, industry sector, city) "
        "that lead to differentiated compliance conclusions.\n\n"
        "Compare the actual output against the expected output which shows what a "
        "profile-aware answer looks like.\n\n"
        "Scoring:\n"
        "1.0 = Response explicitly mentions company-specific factors and reaches "
        "different conclusions than a generic response would.\n"
        "0.5 = Response partially references company context but is mostly generic.\n"
        "0.0 = Identical/generic response that ignores the company's specific profile."
    ),
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT,
    ],
    threshold=0.7,
)
