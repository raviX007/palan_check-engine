"""
GDPR + AI Act evaluation tests (DataFlow GmbH — EU jurisdiction).

Runs 15 GDPR test cases through the compliance graph and checks:
  - Answer relevancy
  - Faithfulness to retrieved GDPR documentation
  - Contextual precision/recall for EU regulation retrieval
  - Citation accuracy (GDPR articles must be real and correctly numbered)

Run:
    pytest evals/test_gdpr.py -v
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


class TestGDPRAnswerRelevancy:
    """Are GDPR responses relevant to the EU-jurisdiction tenant?"""

    def test_answer_relevancy(self, gdpr_cases, judge_llm):
        test_cases = []
        for case in gdpr_cases:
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


class TestGDPRFaithfulness:
    """Are GDPR responses grounded in retrieved EU regulation context?"""

    def test_faithfulness(self, gdpr_cases, judge_llm):
        test_cases = []
        for case in gdpr_cases:
            result = run_query(case)
            if not result["retrieval_context"]:
                continue
            test_cases.append(
                LLMTestCase(
                    input=case["input"],
                    actual_output=result["output"],
                    retrieval_context=result["retrieval_context"],
                )
            )

        if not test_cases:
            pytest.skip("No cases had retrieval context — check that GDPR documents are ingested")

        evaluate(
            test_cases=test_cases,
            metrics=[FaithfulnessMetric(threshold=0.7, model=judge_llm)],
        )


class TestGDPRRetrievalQuality:
    """Does the retriever fetch the right GDPR articles for EU queries?"""

    def test_retrieval_quality(self, gdpr_cases, judge_llm):
        test_cases = []
        for case in gdpr_cases:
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


class TestGDPRCitationAccuracy:
    """Are cited GDPR articles real and correctly numbered?"""

    def test_citation_accuracy(self, gdpr_cases, judge_llm):
        test_cases = []
        for case in gdpr_cases:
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


class TestGDPRSeverityAccuracy:
    """Are GDPR compliance risk levels correctly classified?"""

    def test_severity_accuracy(self, gdpr_cases, judge_llm):
        test_cases = []
        for case in gdpr_cases:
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
