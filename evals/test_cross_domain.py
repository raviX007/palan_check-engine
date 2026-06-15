"""
Cross-domain reasoning evaluation tests.

The 10 cross-domain cases require the engine to reason across DPDP + Labour,
or DPDP + GDPR simultaneously. These are the hardest cases.

Checks:
  - Answer relevancy (does the response address both domains?)
  - Domain coverage (did the router activate the right agents?)
  - Faithfulness across multiple retrieved contexts

Run:
    pytest evals/test_cross_domain.py -v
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


class TestCrossDomainRelevancy:
    """Are cross-domain responses relevant and address all applicable regulations?"""

    def test_answer_relevancy(self, cross_domain_cases, judge_llm):
        test_cases = []
        for case in cross_domain_cases:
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


class TestCrossDomainFaithfulness:
    """Are cross-domain responses grounded in the retrieved multi-regulation context?"""

    def test_faithfulness(self, cross_domain_cases, judge_llm):
        test_cases = []
        for case in cross_domain_cases:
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
            pytest.skip("No cases had retrieval context")

        evaluate(
            test_cases=test_cases,
            metrics=[FaithfulnessMetric(threshold=0.65, model=judge_llm)],
        )


class TestCrossDomainRouting:
    """Did the router correctly activate multiple domain agents?"""

    def test_domain_routing(self, cross_domain_cases):
        failures = []
        for case in cross_domain_cases:
            result = run_query(case)
            expected_domains = set(case.get("expected_domains", []))
            actual_domains = set(result.get("domains", []))

            missing = expected_domains - actual_domains
            if missing:
                failures.append(
                    f"[{case['id']}] Missing domains: {missing}. "
                    f"Expected {expected_domains}, got {actual_domains}"
                )

        if failures:
            pytest.fail("Domain routing failures:\n" + "\n".join(failures))


class TestCrossDomainCitationAccuracy:
    """Are cross-domain citations accurate across multiple regulation sources?"""

    def test_citation_accuracy(self, cross_domain_cases, judge_llm):
        test_cases = []
        for case in cross_domain_cases:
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
