import json
import logging
import logging.config
from typing import AsyncGenerator

logging.config.dictConfig({
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "default": {"format": "%(levelname)s: %(name)s: %(message)s"},
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "stream": "ext://sys.stdout",
            "formatter": "default",
        }
    },
    "root": {"level": "INFO", "handlers": ["console"]},
    # Keep uvicorn's access log on its own handler so HTTP lines stay clean
    "loggers": {
        "uvicorn.access": {"handlers": ["console"], "propagate": False},
        "uvicorn.error": {"handlers": ["console"], "propagate": False},
    },
})

from fastapi import FastAPI, Request, BackgroundTasks, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import get_settings
from app.graph.compliance_graph import compliance_graph
from app.graph.answer_streamer import stream_final_answer
from app.graph.eval_runner import run_eval_stream
from app.tracing.setup import get_langfuse_handler
from app.ingest import pipeline, qdrant_store
from app.utils.exceptions import RegulationCheckError, RateLimitError, RetrieverError
from app.guards.input_guard import check_input, BLOCKED_RESPONSE
from app.guards.output_guard import validate_citations, load_registry
from app.tracing.langfuse_spans import update_trace_session
from app.cache.semantic_cache import cache_lookup, cache_store
from app.memory.conversation_store import load_long_term_context

logger = logging.getLogger(__name__)
settings = get_settings()

_SSE_HEADERS = {
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
    "Connection": "keep-alive",
}

_SEVERITY_WEIGHTS = {"critical": 25, "high": 15, "medium": 8, "low": 3}


def _score_from_findings(findings: list[dict]) -> dict:
    """Derive a 0-100 compliance score and severity band from a list of findings."""
    deduction = 0
    breakdown: dict[str, int] = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    for f in findings:
        if not isinstance(f, dict):
            continue
        level = (f.get("severity") or "low").lower().strip()
        if level in _SEVERITY_WEIGHTS:
            breakdown[level] += 1
            deduction += _SEVERITY_WEIGHTS[level]
    score = max(0, 100 - deduction)
    band = "green" if score >= 75 else "amber" if score >= 50 else "red"
    return {"score": score, "band": band, "gap_count": len(findings), "breakdown": breakdown}


def _sse(event_type: str, data: str) -> str:
    """Format a single SSE event. All data values are JSON strings."""
    return f"event: {event_type}\ndata: {data}\n\n"

app = FastAPI(title="RegulationCheck Engine")


@app.on_event("startup")
async def startup() -> None:
    load_registry()


def _status_for(exc: RegulationCheckError) -> int:
    if isinstance(exc, RateLimitError):
        return 429
    if isinstance(exc, RetrieverError):
        return 502
    return 500


@app.exception_handler(RegulationCheckError)
async def regulationcheck_error_handler(_request: Request, exc: RegulationCheckError) -> JSONResponse:
    return JSONResponse(
        status_code=_status_for(exc),
        content={"error": exc.error_code, "message": exc.message, "details": exc.details},
    )


@app.exception_handler(Exception)
async def generic_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"error": "INTERNAL_ERROR", "message": "An unexpected error occurred. Please try again."},
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS.split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/chat/stream")
async def chat_stream(request: Request):
    body = await request.json()
    query = body["query"]
    tenant_id = body["tenant_id"]
    tenant_profile = body["tenant_profile"]
    conversation_id: str = body.get("conversation_id") or tenant_id
    handler = get_langfuse_handler()

    # §10 Group all spans from this conversation under one Langfuse session
    update_trace_session(
        session_id=conversation_id,
        user_id=tenant_id,
        metadata={"tenant_id": tenant_id},
    )

    # §8 Long-term memory — load tenant profile + recent topics from PostgreSQL.
    # This runs BEFORE the stream so agents see company context from the first token.
    long_term = await load_long_term_context(tenant_id)
    profile_summary = (
        f"{long_term['tenant_profile'].get('name', tenant_id)} — "
        f"{long_term['tenant_profile'].get('industry', '')} "
        f"({long_term['tenant_profile'].get('employee_count', '?')} employees, "
        f"{long_term['tenant_profile'].get('jurisdiction', 'IN')})"
    )
    initial_history: list[dict] = [
        {"role": "system", "content": f"Company profile: {profile_summary}"},
    ]
    if long_term["recent_topics"]:
        initial_history.append({
            "role": "system",
            "content": "Previously discussed: " + "; ".join(long_term["recent_topics"][:5]),
        })
    initial_history.append({"role": "user", "content": query})

    _GRAPH_NODES = {"router", "retriever", "reranker", "dpdp_agent", "labour_agent", "gdpr_agent", "synthesis"}

    async def event_generator() -> AsyncGenerator[str, None]:
        # §17 Input guard — short-circuit before any LLM cost
        guard_result = check_input(query)
        if not guard_result.safe:
            yield _sse("error", json.dumps({"message": BLOCKED_RESPONSE, "code": "INPUT_BLOCKED"}))
            yield _sse("done", json.dumps({"status": "blocked"}))
            return

        # §23 Semantic cache — skip entire pipeline on hit
        cached = await cache_lookup(query)
        if cached:
            yield _sse("token", json.dumps(cached["answer"]))
            yield _sse("done", json.dumps({
                "status": "complete",
                "final_answer": cached["answer"],
                "citations": [],
                "findings": [],
                "from_cache": True,
                "citation_warnings": [],
            }))
            return

        synthesis_output: dict = {}
        domain_responses: list[dict] = []
        graph_warnings: list[dict] = []

        # §8 Short-term memory — thread_id = conversation_id so MemorySaver
        # resumes the same checkpoint on every turn within a session.
        graph_config: dict = {"configurable": {"thread_id": conversation_id}}
        if handler:
            graph_config["callbacks"] = [handler]

        async for event in compliance_graph.astream_events(
            {
                "query": query,
                "tenant_id": tenant_id,
                "tenant_profile": long_term["tenant_profile"] or tenant_profile,
                "conversation_history": initial_history,
                "domains": [],
                "domain_responses": [],
                "warnings": [],
            },
            config=graph_config,
            version="v2",
        ):
            kind = event["event"]
            node = event.get("metadata", {}).get("langgraph_node")

            if node in _GRAPH_NODES and event.get("name") == node:
                if kind == "on_chain_start":
                    yield _sse("trace", json.dumps({"step": node, "status": "running"}))
                elif kind == "on_chain_end":
                    raw = event["data"].get("output")
                    output = raw if isinstance(raw, dict) else {}
                    yield _sse("trace", json.dumps({"step": node, "status": "done"}))
                    if node == "synthesis":
                        synthesis_output = output
                    if node in {"dpdp_agent", "labour_agent", "gdpr_agent"}:
                        domain_responses.extend(output.get("domain_responses") or [])
                    graph_warnings.extend(output.get("warnings") or [])

        # Emit graph-level warnings collected from node outputs
        for w in graph_warnings:
            yield _sse("warning", json.dumps({"type": w.get("code", "UNKNOWN"), "message": w.get("message", ""), "severity": w.get("severity", "warning")}))

        # §14 Stream final answer token-by-token
        yield _sse("trace", json.dumps({"step": "stream_answer", "status": "running"}))
        streamed_answer = ""
        try:
            async for token in stream_final_answer(query, domain_responses or []):
                streamed_answer += token
                yield _sse("token", json.dumps(token))
        except Exception as e:
            logger.warning("[stream] token streaming failed (%s), falling back to synthesis output", e)
            fallback = synthesis_output.get("final_answer", "")
            if fallback:
                streamed_answer = fallback
                yield _sse("token", json.dumps(fallback))
        yield _sse("trace", json.dumps({"step": "stream_answer", "status": "done"}))

        final_answer = streamed_answer or synthesis_output.get("final_answer", "")

        # §18 Output guard — flag hallucinated citations
        output_check = validate_citations(final_answer)
        if not output_check.safe:
            for warning in output_check.warnings:
                yield _sse("warning", json.dumps({"type": "unverified_citation", "message": warning}))

        # §23 Store result in cache for future similar queries
        if final_answer:
            await cache_store(query, final_answer)

        # Compute per-domain scores from findings collected during the run
        all_findings = synthesis_output.get("findings") or []
        domain_scores: dict[str, dict] = {}
        for dr in domain_responses:
            domain = dr.get("domain", "")
            if domain:
                domain_findings = dr.get("findings") or []
                domain_scores[domain] = {
                    **_score_from_findings(domain_findings),
                    "findings": domain_findings,
                }
        domain_scores["overall"] = {
            **_score_from_findings(all_findings),
            "findings": all_findings,
        }

        yield _sse("done", json.dumps({
            "status": "complete",
            "final_answer": final_answer,
            "citations": synthesis_output.get("citations", []),
            "findings": all_findings,
            "domain_scores": domain_scores,
            "from_cache": False,
            "citation_warnings": output_check.warnings,
        }))

    return StreamingResponse(event_generator(), headers=_SSE_HEADERS)


@app.post("/ingest")
async def ingest_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    document_id: str = Form(...),
    doc_type: str = Form(...),
    tenant_id: str = Form(...),
    filename: str = Form(...),
    jurisdiction: str = Form(None),
):
    file_bytes = await file.read()
    background_tasks.add_task(
        pipeline.run,
        document_id=document_id,
        file_bytes=file_bytes,
        filename=filename,
        doc_type=doc_type,
        jurisdiction=jurisdiction,
        tenant_id=tenant_id,
    )
    return {"status": "accepted"}


@app.delete("/documents/{document_id}", status_code=204)
async def delete_document_vectors(document_id: str):
    qdrant_store.delete_document_sections(document_id)


@app.post("/eval/run")
async def run_eval(request: Request):
    body = await request.json()
    domain = body.get("domain", "all")

    async def event_generator() -> AsyncGenerator[str, None]:
        async for event in run_eval_stream(domain=domain):
            yield _sse(event["type"], json.dumps(event))

    return StreamingResponse(event_generator(), headers=_SSE_HEADERS)


@app.post("/report/generate")
async def generate_report(_request: Request):
    # TODO: invoke report_agent graph variant
    return {"status": "not_implemented"}
