"""
Multi-tenant reasoning tests — the killer feature of RegulationCheck.

Same compliance question, different company profile → MUST produce different answers.
A generic answer that ignores company context is a failure, even if factually correct.

Run:
    pytest evals/test_multi_tenant.py -v
"""

import pytest
from deepeval import evaluate
from deepeval.test_case import LLMTestCase

from evals.conftest import run_query
from evals.metrics.multi_tenant import multi_tenant_reasoning


# ---------------------------------------------------------------------------
# Paired queries: same question, different tenants, must yield different answers
# ---------------------------------------------------------------------------

MULTI_TENANT_PAIRS = [
    {
        "query": "Does my company need to appoint a Data Protection Officer under DPDP?",
        "tenants": [
            {
                "slug": "novapay",
                "expected": (
                    "NovaPay as a fintech processing financial/payment data likely qualifies as "
                    "a Significant Data Fiduciary. Section 10(2) mandates a DPO appointment "
                    "based in India reporting to the Board."
                ),
            },
            {
                "slug": "eduspark",
                "expected": (
                    "EduSpark processes children's data under Section 9. A DPO is strongly "
                    "recommended given children's data obligations and potential SDF classification. "
                    "Parental consent requirements add additional complexity."
                ),
            },
            {
                "slug": "dataflow",
                "expected": (
                    "DataFlow GmbH is in EU jurisdiction — DPDP likely does not apply. "
                    "GDPR Article 37 is relevant. With 15 employees and B2B SaaS, DPO is "
                    "not mandatory under GDPR but voluntary appointment is recommended."
                ),
            },
        ],
    },
    {
        "query": "What are our main compliance risks this year?",
        "tenants": [
            {
                "slug": "novapay",
                "expected": (
                    "NovaPay: DPDP SDF classification risk, consent management for payment data, "
                    "PF/ESIC obligations for 45 employees, RBI data localisation overlap."
                ),
            },
            {
                "slug": "eduspark",
                "expected": (
                    "EduSpark: Children's data protection under DPDP Section 9, verifiable "
                    "parental consent, POSH ICC setup for 25 employees, third-party LMS vendor DPA."
                ),
            },
            {
                "slug": "freshbasket",
                "expected": (
                    "FreshBasket: Contract labour compliance for delivery partners, ESIC/PF for "
                    "120 employees, customer data breach notification readiness, "
                    "data accuracy for delivery address data."
                ),
            },
        ],
    },
    {
        "query": "Do we need to register with any regulatory authority for data protection?",
        "tenants": [
            {
                "slug": "novapay",
                "expected": (
                    "NovaPay must register as a Data Fiduciary under DPDP when the Data "
                    "Protection Board establishes its registration process. As a potential SDF, "
                    "registration will be mandatory."
                ),
            },
            {
                "slug": "dataflow",
                "expected": (
                    "DataFlow GmbH must register with the German DPA (BfDI) if applicable. "
                    "GDPR does not require explicit registration but mandatory breach notification "
                    "to the supervisory authority applies."
                ),
            },
        ],
    },
    {
        "query": "What consent do we need to send marketing emails to our customers?",
        "tenants": [
            {
                "slug": "novapay",
                "expected": (
                    "NovaPay needs explicit opt-in consent under DPDP Section 6 before sending "
                    "marketing emails. Financial service promotional emails require separate "
                    "consent from transactional notifications."
                ),
            },
            {
                "slug": "eduspark",
                "expected": (
                    "EduSpark cannot send marketing emails to students under 18 without verifiable "
                    "parental consent under DPDP Section 9. For adult users, explicit consent "
                    "under Section 6 is required. Purpose must match original data collection."
                ),
            },
            {
                "slug": "dataflow",
                "expected": (
                    "DataFlow GmbH needs freely given, specific, informed GDPR consent under "
                    "Article 7 for marketing emails. Consent must be opt-in (not pre-ticked). "
                    "ePrivacy Directive also applies for electronic communications."
                ),
            },
        ],
    },
]


class TestMultiTenantReasoning:
    """Verify that the same question produces meaningfully different answers for different tenants."""

    def test_same_query_different_answers(self, judge_llm):
        test_cases = []
        for pair in MULTI_TENANT_PAIRS:
            for tenant in pair["tenants"]:
                result = run_query({
                    "input": pair["query"],
                    "tenant_slug": tenant["slug"],
                })
                test_cases.append(
                    LLMTestCase(
                        input=f"[{tenant['slug']}] {pair['query']}",
                        actual_output=result["output"],
                        expected_output=tenant["expected"],
                    )
                )

        multi_tenant_reasoning.model = judge_llm
        evaluate(
            test_cases=test_cases,
            metrics=[multi_tenant_reasoning],
        )

    def test_jurisdiction_differentiation(self, judge_llm):
        """EU-jurisdiction tenant (DataFlow) must receive GDPR answers, not DPDP."""
        query = "What are my data processing obligations under applicable privacy law?"

        in_result = run_query({"input": query, "tenant_slug": "novapay"})
        eu_result = run_query({"input": query, "tenant_slug": "dataflow"})

        # Check that GDPR articles appear in DataFlow's answer
        eu_answer_lower = eu_result["output"].lower()
        assert "gdpr" in eu_answer_lower or "general data protection" in eu_answer_lower, (
            f"DataFlow (EU tenant) answer should mention GDPR, got: {eu_result['output'][:300]}"
        )

        # Check that DPDP appears in NovaPay's answer
        in_answer_lower = in_result["output"].lower()
        assert "dpdp" in in_answer_lower or "digital personal data" in in_answer_lower, (
            f"NovaPay (IN tenant) answer should mention DPDP, got: {in_result['output'][:300]}"
        )

    def test_company_size_differentiation(self, judge_llm):
        """Employee count should affect compliance conclusions (e.g. POSH, ESIC thresholds)."""
        query = "Do we need to set up an Internal Complaints Committee under POSH?"

        small_result = run_query({"input": query, "tenant_slug": "eduspark"})   # 25 employees
        large_result = run_query({"input": query, "tenant_slug": "freshbasket"})  # 120 employees

        # Both should require ICC (10+ employee threshold), but responses should differ in scope
        test_cases = [
            LLMTestCase(
                input=f"[eduspark/25 employees] {query}",
                actual_output=small_result["output"],
                expected_output=(
                    "EduSpark with 25 employees must constitute an ICC under POSH Act 2013. "
                    "Mandatory for any employer with 10 or more employees."
                ),
            ),
            LLMTestCase(
                input=f"[freshbasket/120 employees] {query}",
                actual_output=large_result["output"],
                expected_output=(
                    "FreshBasket with 120 employees must constitute an ICC under POSH Act. "
                    "Must also consider contract workers and delivery staff. "
                    "Annual report to District Officer is mandatory."
                ),
            ),
        ]

        multi_tenant_reasoning.model = judge_llm
        evaluate(test_cases=test_cases, metrics=[multi_tenant_reasoning])
