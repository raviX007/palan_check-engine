import json
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import ValidationError

from app.graph.state import AgentState
from app.llm.provider import get_chat_model
from app.prompts.langfuse_prompts import get_prompt
from app.schemas.llm_output import DomainAnalysis
from app.tools import (
    SHARED_TOOLS,
    build_document_search_tool,
    build_dpdp_tools,
    build_profile_lookup_tool,
)

logger = logging.getLogger(__name__)

_MAX_ITERATIONS = 5

_SYSTEM_PROMPT_FALLBACK = """You are a DPDP Act 2023 compliance specialist for Indian companies.

Analyse the company's compliance posture against the Digital Personal Data Protection Act 2023
and DPDP Rules 2025. Use the available tools to:
1. Search specific DPDP Act sections relevant to the query
2. Check whether the company qualifies as a Significant Data Fiduciary (SDF)
3. Search company documents for existing privacy policies and consent mechanisms
4. Retrieve the tenant profile when you need company-specific details

Return your final answer in this exact JSON format (no markdown fences):
{
  "analysis": "<2-4 paragraphs with inline [Source N] citations>",
  "citations": [
    {"source_id": "Source 1", "law": "DPDP Act 2023", "section": "Section X(Y)", "relevance": "one sentence"}
  ],
  "findings": [
    {"severity": "critical|high|medium|low", "title": "...", "description": "...", "source_id": "Source 1"}
  ],
  "confidence": 0.85,
  "answer_completeness": "full|partial|insufficient"
}"""


def _history_context(conversation_history: list) -> str | None:
    """Format recent conversation turns as a plain-text block for the system prompt.
    Returns None when there is no prior history to include.
    """
    turns = [
        m for m in conversation_history
        if isinstance(m, dict) and m.get("role") in ("user", "assistant")
    ]
    if not turns:
        return None
    lines = [f"{m['role'].upper()}: {str(m.get('content', ''))[:300]}" for m in turns[-6:]]
    return "Previous conversation:\n" + "\n".join(lines)


def _to_str(val: object) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        return val.get("summary") or val.get("text") or val.get("analysis") or " ".join(str(v) for v in val.values())
    return str(val) if val else ""


def _parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text.strip())


async def analyze_dpdp(state: AgentState) -> dict:
    tenant_id = state["tenant_id"]
    profile = state.get("tenant_profile") or {}

    all_tools = (
        build_dpdp_tools(tenant_id=tenant_id, tenant_profile=profile)
        + [build_document_search_tool(tenant_id=tenant_id)]
        + [build_profile_lookup_tool(tenant_id=tenant_id, tenant_profile=profile)]
        + SHARED_TOOLS
    )
    tool_map = {t.name: t for t in all_tools}
    llm = get_chat_model().bind_tools(all_tools)

    system_prompt = get_prompt(
        "regulationcheck/dpdp-system",
        fallback_content=_SYSTEM_PROMPT_FALLBACK,
    )
    history_ctx = _history_context(state.get("conversation_history") or [])
    messages = [
        SystemMessage(content=system_prompt),
        *([SystemMessage(content=history_ctx)] if history_ctx else []),
        HumanMessage(content=(
            f"Company: {profile.get('company_name', 'the company')}\n"
            f"Industry: {profile.get('industry', 'technology')}\n"
            f"Employees: {profile.get('employee_count', 'unknown')}\n"
            f"Location: {profile.get('city', 'India')}\n"
            f"Jurisdiction: {profile.get('jurisdiction', 'IN')}\n\n"
            f"Query: {state['query']}"
        )),
    ]

    print(f"\n{'='*60}")
    print(f"[DPDP AGENT] Tool-calling loop started")
    print(f"[DPDP AGENT] Query: {state['query'][:80]}...")
    print(f"[DPDP AGENT] Tools available: {[t.name for t in all_tools]}")
    print(f"{'='*60}")

    last_ai = None
    for iteration in range(_MAX_ITERATIONS):
        response = await llm.ainvoke(messages)
        messages.append(response)
        last_ai = response

        if not response.tool_calls:
            print(f"[DPDP AGENT] Iteration {iteration + 1}: No tool calls — final answer ready\n")
            break

        print(f"\n[DPDP AGENT] Iteration {iteration + 1}: {len(response.tool_calls)} tool call(s)")
        for tc in response.tool_calls:
            name, args, call_id = tc["name"], tc["args"], tc["id"]
            print(f"  → TOOL CALL: {name}")
            print(f"    args: {json.dumps(args, ensure_ascii=False)[:200]}")
            if name not in tool_map:
                result: object = {"error": f"Unknown tool: {name}"}
                print(f"    ✗ ERROR: unknown tool")
            else:
                try:
                    result = await tool_map[name].ainvoke(args)
                    result_preview = json.dumps(result)[:200] if not isinstance(result, str) else result[:200]
                    print(f"    ✓ result: {result_preview}")
                except Exception as e:
                    logger.warning("[dpdp_agent] tool %s failed: %s", name, e)
                    result = {"error": str(e)}
                    print(f"    ✗ FAILED: {e}")
            messages.append(ToolMessage(
                content=json.dumps(result) if not isinstance(result, str) else result,
                tool_call_id=call_id,
            ))

    content = (last_ai.content or "") if last_ai else ""
    data: dict = {}
    try:
        data = _parse_json(content)
        DomainAnalysis(**data)
    except (ValidationError, Exception):
        logger.warning("[dpdp_agent] structured parse failed, using raw response")
        data = {"analysis": content, "citations": [], "findings": []}

    return {
        "domain_responses": [{
            "domain": "dpdp",
            "analysis": _to_str(data.get("analysis", "")),
            "citations": data.get("citations") or [],
            "findings": data.get("findings") or [],
        }]
    }
