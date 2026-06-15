"""
Labour Code evaluation tests.

Runs 15 Labour law test cases through the compliance graph and checks:
  - Answer relevancy
  - Faithfulness to retrieved context
  - Citation accuracy (are cited Acts/sections valid?)
  - Severity classification

Run:
    pytest evals/test_labour.py -v
"""

import pytest
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
)

from evals.conftest import run_query
from evals.metrics.citation_accuracy import citation_accuracy
from evals.metrics.severity_accuracy import severity_accuracy


class TestLabourAnswerRelevancy:
    """Are Labour law responses relevant and actionable?"""

    def test_answer_relevancy(self, labour_cases, judge_llm):
        test_cases = []
        for case in labour_cases:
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


class TestLabourFaithfulness:
    """Are Labour responses grounded in retrieved regulatory context?"""

    def test_faithfulness(self, labour_cases, judge_llm):
        test_cases = []
        for case in labour_cases:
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
            pytest.skip("No cases had retrieval context — check that Labour documents are ingested")

        evaluate(
            test_cases=test_cases,
            metrics=[FaithfulnessMetric(threshold=0.7, model=judge_llm)],
        )


class TestLabourCitationAccuracy:
    """Are cited Labour law sections/Acts valid?"""

    def test_citation_accuracy(self, labour_cases, judge_llm):
        test_cases = []
        for case in labour_cases:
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


class TestLabourSeverityAccuracy:
    """Are Labour compliance risk levels correctly classified?"""

    def test_severity_accuracy(self, labour_cases, judge_llm):
        test_cases = []
        for case in labour_cases:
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
