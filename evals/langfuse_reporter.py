"""
Push eval results to Langfuse as scores for tracking over time.

Each eval run creates a Langfuse trace with per-metric scores.
Results are visible in the Langfuse dashboard under the "eval" tag.
"""

import logging
from datetime import datetime, timezone

from langfuse import Langfuse
from app.config import get_settings

logger = logging.getLogger(__name__)


def _get_langfuse() -> Langfuse | None:
    settings = get_settings()
    if not settings.LANGFUSE_PUBLIC_KEY or not settings.LANGFUSE_SECRET_KEY:
        logger.warning("[langfuse_reporter] LANGFUSE keys not configured — skipping reporting")
        return None
    return Langfuse(
        public_key=settings.LANGFUSE_PUBLIC_KEY,
        secret_key=settings.LANGFUSE_SECRET_KEY,
        host=settings.LANGFUSE_HOST,
    )


def report_eval_run(results: list[dict], run_name: str | None = None) -> None:
    """
    Report eval results to Langfuse as scores.

    Each result dict must contain:
      - case_id: str
      - metric_name: str
      - score: float (0.0 – 1.0)
      - passed: bool
      - reason: str (optional — judge explanation)
      - domain: str (optional — "dpdp" / "labour" / "gdpr" / "cross")
    """
    lf = _get_langfuse()
    if not lf:
        return

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M")
    name = run_name or f"eval-run-{timestamp}"

    trace = lf.trace(
        name=name,
        metadata={
            "type": "eval",
            "timestamp": timestamp,
            "total_cases": len(results),
            "passed": sum(1 for r in results if r.get("passed")),
        },
        tags=["eval"],
    )

    for result in results:
        trace.score(
            name=result["metric_name"],
            value=result["score"],
            comment=result.get("reason", ""),
            data_type="NUMERIC",
        )

    lf.flush()

    passed = sum(1 for r in results if r.get("passed"))
    total = len(results)
    logger.info("[langfuse_reporter] Reported %d/%d passing scores to Langfuse run '%s'", passed, total, name)
    print(f"📊 Langfuse: {passed}/{total} scores reported → run '{name}'")


def report_domain_summary(domain_results: dict[str, list[dict]], run_name: str | None = None) -> None:
    """
    Report per-domain pass rates as a single summary trace.

    domain_results: {"dpdp": [...], "labour": [...], "gdpr": [...], "cross": [...]}
    """
    lf = _get_langfuse()
    if not lf:
        return

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M")
    name = run_name or f"eval-summary-{timestamp}"

    all_results = [r for results in domain_results.values() for r in results]
    total = len(all_results)
    passed = sum(1 for r in all_results if r.get("passed"))

    trace = lf.trace(
        name=name,
        metadata={
            "type": "eval-summary",
            "timestamp": timestamp,
            "overall_pass_rate": round(passed / total, 3) if total else 0,
        },
        tags=["eval", "summary"],
    )

    # Per-domain pass rates
    for domain, results in domain_results.items():
        if not results:
            continue
        domain_passed = sum(1 for r in results if r.get("passed"))
        domain_total = len(results)
        trace.score(
            name=f"pass_rate_{domain}",
            value=round(domain_passed / domain_total, 3),
            comment=f"{domain_passed}/{domain_total} cases passed",
            data_type="NUMERIC",
        )

    trace.score(
        name="overall_pass_rate",
        value=round(passed / total, 3) if total else 0,
        comment=f"{passed}/{total} total cases passed",
        data_type="NUMERIC",
    )

    lf.flush()
    print(f"📊 Langfuse summary: {passed}/{total} ({round(passed/total*100)}%) → run '{name}'")
