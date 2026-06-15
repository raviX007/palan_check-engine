from typing import TypedDict, Annotated
from operator import add


class AgentState(TypedDict):
    # Input
    query: str
    tenant_id: str
    tenant_profile: dict
    # Annotated[list, add] so the MemorySaver checkpointer accumulates messages
    # across turns (new messages are appended, not overwritten).
    conversation_history: Annotated[list, add]

    # Router output
    domains: list[str]          # ["dpdp", "labour", "gdpr"]
    router_confidence: float

    # Retrieval output
    retrieved_chunks: list[dict]   # [{content, source, score, chunk_id}, ...]
    reranked_chunks: list[dict]

    # Domain agent outputs (accumulated with add reducer for parallel fan-in)
    domain_responses: Annotated[list[dict], add]
    # Each: {domain, analysis, citations, findings: [{severity, title, description}]}

    # Warnings accumulated from graph nodes (code, message, severity)
    warnings: Annotated[list[dict], add]

    # Final output
    final_answer: str
    citations: list[dict]
    findings: list[dict]
    agent_trace: list[dict]
    latency_ms: float
    cost_inr: float
