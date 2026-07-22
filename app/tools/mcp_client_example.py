"""MCP Client Example — Doc 9 Section 9.4.

Shows two ways to consume the RegulationCheck MCP server:

1. Direct call  — connect, list tools, call one tool (simplest test)
2. LangGraph    — wire MCP tools into a React agent (the production pattern)

Run:
    python -m app.tools.mcp_client_example
"""
import asyncio
import json

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


# ---------------------------------------------------------------------------
# Pattern 1 — Direct call (for testing / debugging the MCP server)
# ---------------------------------------------------------------------------

async def direct_call_example() -> None:
    """Connect to the MCP server, list available tools, and run one tool call."""

    server_params = StdioServerParameters(
        command="python",
        args=["-m", "app.tools.mcp_server"],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # 1. Discover what tools the server offers
            tools_response = await session.list_tools()
            tool_names = [t.name for t in tools_response.tools]
            print("Available MCP tools:", tool_names)

            # 2. Call check_sdf_status — pure logic, no DB needed
            result = await session.call_tool(
                "check_sdf_status",
                {
                    "industry": "fintech",
                    "processes_sensitive_data": True,
                    "estimated_users": 500_000,
                },
            )
            data = json.loads(result.content[0].text)
            print("\ncheck_sdf_status result:")
            print(json.dumps(data, indent=2))

            # 3. Call get_compliance_score
            score_result = await session.call_tool(
                "get_compliance_score",
                {
                    "domain": "dpdp",
                    "finding_severities": ["critical", "high", "medium", "low", "low"],
                },
            )
            score_data = json.loads(score_result.content[0].text)
            print("\nget_compliance_score result:")
            print(json.dumps(score_data, indent=2))


# ---------------------------------------------------------------------------
# Pattern 2 — LangGraph React agent using MCP tools (Doc 9 Section 9.4)
# ---------------------------------------------------------------------------

async def langgraph_with_mcp_example(
    query: str = "Does NovaPay need a DPO under DPDP Act?",
    tenant_id: str = "11111111-1111-1111-1111-111111111111",
) -> str:
    """Wire MCP tools into a LangGraph React agent.

    This is the production pattern: agents discover tools at runtime from
    the MCP server rather than importing them directly. This means you can
    add new tools to mcp_server.py and all agents get them without code changes.
    """
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langgraph.prebuilt import create_react_agent
    from app.llm.provider import get_chat_model

    server_params = {
        "regulationcheck": {
            "command": "python",
            "args": ["-m", "app.tools.mcp_server"],
            "transport": "stdio",
        }
    }

    async with MultiServerMCPClient(server_params) as client:
        # All 9 tools from mcp_server.py become LangChain-compatible tools
        mcp_tools = client.get_tools()
        print(f"MCP tools loaded: {[t.name for t in mcp_tools]}")

        llm = get_chat_model()
        agent = create_react_agent(llm, tools=mcp_tools)

        result = await agent.ainvoke({
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"Tenant ID: {tenant_id}\n"
                        f"Company: NovaPay (fintech, 45 employees, Bengaluru, India)\n\n"
                        f"Question: {query}"
                    ),
                }
            ]
        })

        final = result["messages"][-1].content
        print("\nAgent answer:")
        print(final)
        return final


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "direct"

    if mode == "direct":
        print("=== Direct MCP call example ===\n")
        asyncio.run(direct_call_example())
    elif mode == "langgraph":
        print("=== LangGraph + MCP example ===\n")
        asyncio.run(langgraph_with_mcp_example())
    else:
        print(f"Unknown mode '{mode}'. Use: python -m app.tools.mcp_client_example [direct|langgraph]")
