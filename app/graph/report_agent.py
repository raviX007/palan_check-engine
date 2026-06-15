from app.graph.state import AgentState


async def generate_report(state: AgentState) -> dict:
    """Generate a structured compliance report for the tenant."""
    # TODO: call Gemini Pro to produce a full report with sections:
    # executive summary, findings by domain, recommendations, action plan
    return {
        "final_answer": "",
        "citations": [],
        "agent_trace": [],
    }
