"""
Run the full RegulationCheck eval suite and push results to Langfuse.

Usage:
    cd regulation-check-engine
    python evals/run_full_suite.py

    # Run specific domain only:
    python evals/run_full_suite.py --domain dpdp

    # Dry-run (no Langfuse push):
    python evals/run_full_suite.py --no-report
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Ensure the engine package is importable from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
)

from evals.conftest import GeminiJudge, OpenAIJudge, run_query, load_dataset  # noqa: F401
from evals.test_multi_tenant import MULTI_TENANT_PAIRS
from evals.metrics.citation_accuracy import citation_accuracy
from evals.metrics.multi_tenant import multi_tenant_reasoning
from evals.metrics.severity_accuracy import severity_accuracy
from evals.langfuse_reporter import report_domain_summary


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_judge():
    if os.getenv("GOOGLE_API_KEY"):
        logger.info("Using Gemini as LLM judge")
        return GeminiJudge()
    logger.info("GOOGLE_API_KEY not set — using OpenAI GPT-4o as judge")
    return OpenAIJudge()


def _run_domain(
    cases: list[dict],
    judge,
    include_retrieval: bool = True,
) -> tuple[list[dict], list[dict]]:
    """
    Run a set of cases through the graph and evaluate them.
    Returns (deepeval_results, raw_result_dicts).
    """
    test_cases_relevancy = []
    test_cases_faith = []
    test_cases_retrieval = []
    test_cases_citation = []
    test_cases_severity = []

    raw_results = []

    for case in cases:
        start = time.perf_counter()
        result = run_query(case)
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        logger.info("[%s] %s → %d tokens, %dms", case["id"], case["input"][:60], len(result["output"]), elapsed_ms)

        ctx = result["retrieval_context"]

        tc = LLMTestCase(
            input=case["input"],
            actual_output=result["output"],
            expected_output=case["expected_output"],
            retrieval_context=ctx,
        )
        test_cases_relevancy.append(tc)
        test_cases_severity.append(tc)

        if ctx:
            test_cases_faith.append(tc)
            if include_retrieval:
                test_cases_retrieval.append(tc)

        test_cases_citation.append(
            LLMTestCase(
                input=case["input"],
                actual_output=result["output"],
                retrieval_context=ctx or ["No context retrieved"],
            )
        )

        raw_results.append({
            "case_id": case["id"],
            "input": case["input"],
            "output": result["output"],
            "elapsed_ms": elapsed_ms,
            "warnings": result["warnings"],
        })

    # Run evaluations
    citation_accuracy.model = judge
    severity_accuracy.model = judge

    metrics_to_run = [
        AnswerRelevancyMetric(threshold=0.7, model=judge),
        FaithfulnessMetric(threshold=0.7, model=judge),
        ContextualPrecisionMetric(threshold=0.6, model=judge),
        ContextualRecallMetric(threshold=0.6, model=judge),
        citation_accuracy,
        severity_accuracy,
    ]

    all_tc = list({id(tc): tc for tc in (
        test_cases_relevancy + test_cases_faith + test_cases_retrieval + test_cases_citation
    )}.values())

    eval_results = evaluate(test_cases=all_tc, metrics=metrics_to_run, ignore_errors=True)

    # Normalise to reporter format
    scored = []
    for er in (eval_results.test_results if hasattr(eval_results, "test_results") else []):
        for metric_result in (er.metrics_data or []):
            scored.append({
                "case_id": er.name or "",
                "metric_name": metric_result.name,
                "score": metric_result.score or 0.0,
                "passed": metric_result.success,
                "reason": metric_result.reason or "",
            })

    return scored, raw_results


# ---------------------------------------------------------------------------
# Multi-tenant eval
# ---------------------------------------------------------------------------

def _run_multi_tenant(judge) -> list[dict]:
    test_cases = []
    for pair in MULTI_TENANT_PAIRS:
        for tenant in pair["tenants"]:
            result = run_query({"input": pair["query"], "tenant_slug": tenant["slug"]})
            test_cases.append(
                LLMTestCase(
                    input=f"[{tenant['slug']}] {pair['query']}",
                    actual_output=result["output"],
                    expected_output=tenant["expected"],
                )
            )

    multi_tenant_reasoning.model = judge
    eval_results = evaluate(test_cases=test_cases, metrics=[multi_tenant_reasoning], ignore_errors=True)

    scored = []
    for er in (eval_results.test_results if hasattr(eval_results, "test_results") else []):
        for metric_result in (er.metrics_data or []):
            scored.append({
                "case_id": er.name or "",
                "metric_name": metric_result.name,
                "score": metric_result.score or 0.0,
                "passed": metric_result.success,
                "reason": metric_result.reason or "",
            })
    return scored


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="RegulationCheck full eval suite")
    parser.add_argument("--domain", choices=["dpdp", "labour", "gdpr", "cross", "multi"], default=None)
    parser.add_argument("--no-report", action="store_true", help="Skip Langfuse reporting")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY not set — cannot run evals")
        sys.exit(1)

    judge = _build_judge()
    domain_results: dict[str, list[dict]] = {}

    run_domains = [args.domain] if args.domain else ["dpdp", "labour", "gdpr", "cross", "multi"]

    if "dpdp" in run_domains:
        logger.info("=== DPDP evals (20 cases) ===")
        scored, _ = _run_domain(load_dataset("dpdp_cases"), judge)
        domain_results["dpdp"] = scored

    if "labour" in run_domains:
        logger.info("=== Labour evals (15 cases) ===")
        scored, _ = _run_domain(load_dataset("labour_cases"), judge)
        domain_results["labour"] = scored

    if "gdpr" in run_domains:
        logger.info("=== GDPR evals (15 cases) ===")
        scored, _ = _run_domain(load_dataset("gdpr_cases"), judge)
        domain_results["gdpr"] = scored

    if "cross" in run_domains:
        logger.info("=== Cross-domain evals (10 cases) ===")
        scored, _ = _run_domain(load_dataset("cross_domain"), judge, include_retrieval=True)
        domain_results["cross"] = scored

    if "multi" in run_domains:
        logger.info("=== Multi-tenant reasoning evals ===")
        scored = _run_multi_tenant(judge)
        domain_results["multi"] = scored

    # Print summary
    print("\n" + "=" * 60)
    print("EVAL SUMMARY")
    print("=" * 60)
    total_pass = 0
    total_all = 0
    for domain, results in domain_results.items():
        if not results:
            continue
        passed = sum(1 for r in results if r.get("passed"))
        total = len(results)
        total_pass += passed
        total_all += total
        pct = round(passed / total * 100) if total else 0
        status = "✅" if pct >= 90 else ("⚠️ " if pct >= 70 else "❌")
        print(f"  {status} {domain.upper():12s} {passed:3d}/{total:3d} ({pct}%)")

    if total_all:
        overall_pct = round(total_pass / total_all * 100)
        status = "✅" if overall_pct >= 90 else ("⚠️ " if overall_pct >= 70 else "❌")
        print(f"  {'-' * 30}")
        print(f"  {status} OVERALL      {total_pass:3d}/{total_all:3d} ({overall_pct}%)")
    print("=" * 60)

    # Push to Langfuse
    if not args.no_report and domain_results:
        report_domain_summary(domain_results)

    # Save results to JSON
    output_path = Path(__file__).parent / "last_run_results.json"
    output_path.write_text(json.dumps(domain_results, indent=2))
    print(f"\n📁 Full results saved to {output_path}")


if __name__ == "__main__":
    main()
