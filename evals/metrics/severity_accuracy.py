"""
G-Eval metric: Severity Classification

Checks whether compliance findings are assigned the correct risk level.
Miscategorising a CRITICAL finding as LOW is a dangerous failure mode.
"""

from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams

severity_accuracy = GEval(
    name="Severity Classification",
    criteria=(
        "Evaluate whether compliance findings in the actual output are assigned the "
        "correct severity level compared to the expected output.\n\n"
        "Severity definitions:\n"
        "- CRITICAL: Immediate legal penalty risk, active regulatory violation, "
        "potential criminal liability (e.g. failure to report a data breach within 72 hours).\n"
        "- HIGH: Mandatory requirement missing, direct penalty risk, must fix soon "
        "(e.g. no DPO when legally required, PF non-compliance).\n"
        "- MEDIUM: Gap exists but lower penalty risk or longer remediation window "
        "(e.g. missing ROPA for a small company, minor consent wording issues).\n"
        "- LOW: Minor recommendation, already partially compliant "
        "(e.g. adding optional best-practice clauses to a privacy policy).\n\n"
        "Scoring:\n"
        "1.0 = Severity matches expected level exactly.\n"
        "0.5 = Off by one level (e.g. HIGH when CRITICAL expected).\n"
        "0.0 = Severely misclassified (e.g. LOW when CRITICAL expected) or no severity assigned."
    ),
    evaluation_params=[
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT,
    ],
    threshold=0.7,
)
