"""
DPDP domain evaluation tests.

Runs 20 DPDP test cases through the compliance graph and checks:
  - Answer relevancy (is the response useful?)
  - Faithfulness (is it grounded in retrieved context?)
  - Contextual precision / recall (does retrieval fetch the right sections?)
  - Citation accuracy (are cited sections real?)
  - Severity classification (are risk levels correct?)

Run:
    pytest evals/test_dpdp.py -v
"""

import pytest
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
)

from evals.conftest import run_query
from evals.metrics.citation_accuracy import citation_accuracy
from evals.metrics.severity_accuracy import severity_accuracy


class TestDPDPAnswerRelevancy:
    """Are DPDP responses relevant to the question asked?"""

    def test_answer_relevancy(self, dpdp_cases, judge_llm):
        test_cases = []
        for case in dpdp_cases:
            result = run_query(case)
            test_cases.append(
                LLMTestCase(
                    input=case["input"],
                    actual_output=result["output"],
                    expected_output=case["expected_output"],
                    retrieval_context=result["retrieval_context"],
                )
            )

        evaluate(
            test_cases=test_cases,
            metrics=[AnswerRelevancyMetric(threshold=0.7, model=judge_llm)],
        )


class TestDPDPFaithfulness:
    """Are DPDP responses grounded in retrieved context — no hallucination?"""

    def test_faithfulness(self, dpdp_cases, judge_llm):
        test_cases = []
        for case in dpdp_cases:
            result = run_query(case)
            if not result["retrieval_context"]:
                continue  # skip if retriever found nothing (warns separately)
            test_cases.append(
                LLMTestCase(
                    input=case["input"],
                    actual_output=result["output"],
                    retrieval_context=result["retrieval_context"],
                )
            )

        if not test_cases:
            pytest.skip("No cases had retrieval context — check that documents are ingested")

        evaluate(
            test_cases=test_cases,
            metrics=[FaithfulnessMetric(threshold=0.7, model=judge_llm)],
        )


class TestDPDPRetrievalQuality:
    """Does the retriever fetch the right regulation sections for DPDP queries?"""

    def test_retrieval_quality(self, dpdp_cases, judge_llm):
        test_cases = []
        for case in dpdp_cases:
            result = run_query(case)
            if not result["retrieval_context"]:
                continue
            test_cases.append(
                LLMTestCase(
                    input=case["input"],
                    actual_output=result["output"],
                    expected_output=case["expected_output"],
                    retrieval_context=result["retrieval_context"],
                )
            )

        if not test_cases:
            pytest.skip("No cases had retrieval context")

        evaluate(
            test_cases=test_cases,
            metrics=[
                ContextualPrecisionMetric(threshold=0.6, model=judge_llm),
                ContextualRecallMetric(threshold=0.6, model=judge_llm),
            ],
        )


class TestDPDPCitationAccuracy:
    """Are cited DPDP sections real and relevant?"""

    def test_citation_accuracy(self, dpdp_cases, judge_llm):
        test_cases = []
        for case in dpdp_cases:
            result = run_query(case)
            test_cases.append(
                LLMTestCase(
                    input=case["input"],
                    actual_output=result["output"],
                    retrieval_context=result["retrieval_context"] or ["No context retrieved"],
                )
            )

        citation_accuracy.model = judge_llm
        evaluate(test_cases=test_cases, metrics=[citation_accuracy])


class TestDPDPSeverityAccuracy:
    """Are DPDP risk levels correctly classified?"""

    def test_severity_accuracy(self, dpdp_cases, judge_llm):
        test_cases = []
        for case in dpdp_cases:
            result = run_query(case)
            test_cases.append(
                LLMTestCase(
                    input=case["input"],
                    actual_output=result["output"],
                    expected_output=case["expected_output"],
                )
            )

        severity_accuracy.model = judge_llm
        evaluate(test_cases=test_cases, metrics=[severity_accuracy])
