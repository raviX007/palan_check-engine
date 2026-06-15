"""
G-Eval metric: Citation Accuracy

Checks that cited regulation sections are real, relevant, and not hallucinated.
Threshold is higher (0.8) because fabricated legal citations are a critical failure mode.
"""

from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams

citation_accuracy = GEval(
    name="Citation Accuracy",
    criteria=(
        "Evaluate whether the citations in the actual output correctly reference "
        "real sections of Indian or EU regulations. Score based on:\n"
        "1) Section numbers are valid (e.g. 'DPDP Sec 6(1)(b)' is real, 'DPDP Sec 99' is not).\n"
        "2) The cited section is directly relevant to the claim being made in the answer.\n"
        "3) No fabricated or hallucinated regulation sections are cited.\n"
        "4) Citations match the retrieval context where available.\n"
        "Score 1.0 = all citations accurate and relevant. "
        "Score 0.0 = fabricated citations or sections that do not exist."
    ),
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.RETRIEVAL_CONTEXT,
    ],
    threshold=0.8,
)
