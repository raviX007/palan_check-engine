"""
Eval runner: streams test-case results through the compliance graph + LLM judge.

Called by POST /eval/run in main.py.
Each case is run through compliance_graph.ainvoke(), then scored by the judge LLM.
"""

import json
import logging
import re
import time
from pathlib import Path
from typing import AsyncGenerator

from app.graph.compliance_graph import compliance_graph
from app.llm.provider import get_chat_model

logger = logging.getLogger(__name__)

_DATASETS_DIR = Path(__file__).resolve().parents[1].parent / "evals" / "datasets"

TENANT_PROFILES = {
    "novapay":     {"id": "11111111-1111-1111-1111-111111111111", "company_name": "NovaPay",        "industry": "Fintech",          "city": "Bengaluru", "employee_count": 45,  "jurisdiction": "IN"},
    "freshbasket": {"id": "22222222-2222-2222-2222-222222222222", "company_name": "FreshBasket",    "industry": "Grocery Delivery", "city": "Mumbai",    "employee_count": 120, "jurisdiction": "IN"},
    "eduspark":    {"id": "33333333-3333-3333-3333-333333333333", "company_name": "EduSpark",       "industry": "EdTech",           "city": "Hyderabad", "employee_count": 25,  "jurisdiction": "IN"},
    "dataflow":    {"id": "44444444-4444-4444-4444-444444444444", "company_name": "DataFlow GmbH",  "industry": "B2B SaaS",         "city": "Berlin",    "employee_count": 15,  "jurisdiction": "EU"},
}

DOMAIN_DATASETS = {
    "dpdp":   "dpdp_cases",
    "labour": "labour_cases",
    "gdpr":   "gdpr_cases",
    "cross":  "cross_domain",
}


def _load_cases(domain: str) -> list[dict]:
    path = _DATASETS_DIR / f"{DOMAIN_DATASETS[domain]}.json"
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return json.loads(path.read_text())


def _all_cases() -> list[tuple[str, dict]]:
    result = []
    for domain in ["dpdp", "labour", "gdpr", "cross"]:
        for case in _load_cases(domain):
            result.append((domain, case))
    return result


async def _run_case(case: dict) -> dict:
    profile = TENANT_PROFILES.get(case["tenant_slug"], {})
    result = await compliance_graph.ainvoke({
        "query": case["input"],
        "tenant_id": profile.get("id", ""),
        "tenant_profile": profile,
        "conversation_history": [],
        "domains": [],
        "domain_responses": [],
        "warnings": [],
    })
    return {
        "output": result.get("final_answer", ""),
        "retrieval_context": [c.get("content", "") for c in (result.get("reranked_chunks") or [])],
        "domains": result.get("domains", []),
    }


_JUDGE_PROMPT = """\
You are a compliance accuracy judge. Score the ACTUAL answer against the EXPECTED answer.

Query: {query}
Expected: {expected}
Actual: {actual}

Respond with JSON only:
{{"score": <0.0-1.0>, "passed": <true if score >= 0.7>, "reason": "<one sentence>"}}"""


def _strip_json(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


async def _judge(case: dict, actual_output: str) -> dict:
    llm = get_chat_model(temperature=0, max_tokens=200)
    prompt = _JUDGE_PROMPT.format(
        query=case["input"],
        expected=case["expected_output"],
        actual=actual_output,
    )
    try:
        response = await llm.ainvoke(prompt)
        data = json.loads(_strip_json(response.content))
        score = float(data.get("score", 0.0))
        return {
            "score": round(score, 3),
            "passed": bool(data.get("passed", score >= 0.7)),
            "reason": data.get("reason", ""),
        }
    except Exception as e:
        logger.warning("[eval_runner] judge failed for %s: %s", case["id"], e)
        return {"score": 0.0, "passed": False, "reason": f"Judge error: {e}"}


async def run_eval_stream(domain: str = "all") -> AsyncGenerator[dict, None]:
    """
    Async generator — yields event dicts as each case completes.

    Event types:
      start    — {"total": N, "domains": [...]}
      progress — {"case_id", "domain", "status": "running"|"done", "score", "passed", "reason", "output"}
      summary  — {"domain", "passed", "total", "pass_rate"}
      done     — {"total", "passed", "overall_pass_rate", "domain_summary", "failed_cases", "duration_seconds"}
    """
    if domain == "all":
        cases_by_domain = [(d, c) for d in ["dpdp", "labour", "gdpr", "cross"] for c in _load_cases(d)]
    else:
        cases_by_domain = [(domain, c) for c in _load_cases(domain)]

    total = len(cases_by_domain)
    yield {"type": "start", "total": total, "domains": list(dict.fromkeys(d for d, _ in cases_by_domain))}

    domain_stats: dict[str, dict] = {}
    failed_cases: list[dict] = []
    suite_start = time.perf_counter()

    for dom, case in cases_by_domain:
        yield {"type": "progress", "case_id": case["id"], "domain": dom, "status": "running"}

        case_start = time.perf_counter()
        try:
            result = await _run_case(case)
            judgment = await _judge(case, result["output"])
        except Exception as e:
            logger.error("[eval_runner] case %s failed: %s", case["id"], e)
            result = {"output": "", "retrieval_context": [], "domains": []}
            judgment = {"score": 0.0, "passed": False, "reason": f"Pipeline error: {e}"}

        elapsed_ms = int((time.perf_counter() - case_start) * 1000)

        if dom not in domain_stats:
            domain_stats[dom] = {"passed": 0, "total": 0}
        domain_stats[dom]["total"] += 1
        if judgment["passed"]:
            domain_stats[dom]["passed"] += 1
        else:
            failed_cases.append({
                "case_id": case["id"],
                "domain": dom,
                "input": case["input"][:120],
                "expected": case["expected_output"][:200],
                "got": (result["output"] or "")[:200],
            })

        yield {
            "type": "progress",
            "case_id": case["id"],
            "domain": dom,
            "status": "done",
            "score": judgment["score"],
            "passed": judgment["passed"],
            "reason": judgment["reason"],
            "elapsed_ms": elapsed_ms,
        }

    # Per-domain summaries
    for dom, stats in domain_stats.items():
        pass_rate = round(stats["passed"] / stats["total"], 3) if stats["total"] else 0
        domain_stats[dom]["pass_rate"] = pass_rate
        yield {"type": "summary", "domain": dom, **stats}

    total_passed = sum(s["passed"] for s in domain_stats.values())
    overall_pass_rate = round(total_passed / total, 3) if total else 0
    duration = round(time.perf_counter() - suite_start, 1)

    yield {
        "type": "done",
        "total": total,
        "passed": total_passed,
        "overall_pass_rate": overall_pass_rate,
        "domain_summary": domain_stats,
        "failed_cases": failed_cases,
        "duration_seconds": duration,
    }
