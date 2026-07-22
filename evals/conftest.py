"""
Shared pytest fixtures for the RegulationCheck eval suite.

Tenant profiles are fixtures (not DB calls) so evals run without a live API server.
The compliance_graph is invoked directly — this suite tests the engine, not the HTTP layer.
"""

import asyncio
import json
import os
import pytest
from pathlib import Path

from deepeval.models import DeepEvalBaseLLM
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI


# ---------------------------------------------------------------------------
# LLM judge
# ---------------------------------------------------------------------------

class GeminiJudge(DeepEvalBaseLLM):
    """Gemini as LLM judge — avoids evaluating GPT-4o-mini output with GPT-4o-mini."""

    def __init__(self):
        api_key = os.getenv("GOOGLE_API_KEY", "")
        self.model = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            google_api_key=api_key,
            temperature=0,
        )

    def generate(self, prompt: str, **kwargs) -> str:
        response = self.model.invoke(prompt)
        return response.content

    async def a_generate(self, prompt: str, **kwargs) -> str:
        response = await self.model.ainvoke(prompt)
        return response.content

    def get_model_name(self) -> str:
        return "gemini-1.5-flash"


class OpenAIJudge(DeepEvalBaseLLM):
    """Fallback judge using GPT-4o — used when GOOGLE_API_KEY is absent."""

    def __init__(self):
        self.model = ChatOpenAI(model="gpt-4o", temperature=0)

    def generate(self, prompt: str, **kwargs) -> str:
        return self.model.invoke(prompt).content

    async def a_generate(self, prompt: str, **kwargs) -> str:
        return (await self.model.ainvoke(prompt)).content

    def get_model_name(self) -> str:
        return "gpt-4o"


@pytest.fixture(scope="session")
def judge_llm():
    if os.getenv("GOOGLE_API_KEY"):
        return GeminiJudge()
    return OpenAIJudge()


# ---------------------------------------------------------------------------
# Tenant profile fixtures (mirrors regulation-check-api seed_tenants.py)
# ---------------------------------------------------------------------------

TENANT_PROFILES = {
    "novapay": {
        "id": "11111111-1111-1111-1111-111111111111",
        "company_name": "NovaPay",
        "industry": "Fintech",
        "city": "Bengaluru",
        "employee_count": 45,
        "jurisdiction": "IN",
    },
    "freshbasket": {
        "id": "22222222-2222-2222-2222-222222222222",
        "company_name": "FreshBasket",
        "industry": "Grocery Delivery",
        "city": "Mumbai",
        "employee_count": 120,
        "jurisdiction": "IN",
    },
    "eduspark": {
        "id": "33333333-3333-3333-3333-333333333333",
        "company_name": "EduSpark",
        "industry": "EdTech",
        "city": "Hyderabad",
        "employee_count": 25,
        "jurisdiction": "IN",
    },
    "dataflow": {
        "id": "44444444-4444-4444-4444-444444444444",
        "company_name": "DataFlow GmbH",
        "industry": "B2B SaaS",
        "city": "Berlin",
        "employee_count": 15,
        "jurisdiction": "EU",
    },
}


def get_tenant_profile(slug: str) -> dict:
    profile = TENANT_PROFILES.get(slug)
    if not profile:
        raise ValueError(f"Unknown tenant slug: {slug!r}. Valid: {list(TENANT_PROFILES)}")
    return profile


# ---------------------------------------------------------------------------
# Graph runner
# ---------------------------------------------------------------------------

def run_query(case: dict) -> dict:
    """Invoke the compliance graph synchronously and return a result dict."""
    from app.graph.compliance_graph import compliance_graph

    profile = get_tenant_profile(case["tenant_slug"])

    result = asyncio.run(
        compliance_graph.ainvoke(
            {
                "query": case["input"],
                "tenant_id": profile["id"],
                "tenant_profile": profile,
                "conversation_history": [],
                "domains": [],
                "domain_responses": [],
                "warnings": [],
            }
        )
    )

    return {
        "output": result.get("final_answer", ""),
        "retrieval_context": [c.get("content", "") for c in (result.get("reranked_chunks") or [])],
        "citations": result.get("citations", []),
        "findings": result.get("findings", []),
        "domains": result.get("domains", []),
        "warnings": result.get("warnings", []),
    }


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------

def load_dataset(name: str) -> list[dict]:
    path = Path(__file__).parent / "datasets" / f"{name}.json"
    with open(path) as f:
        return json.load(f)


@pytest.fixture(scope="session")
def dpdp_cases():
    return load_dataset("dpdp_cases")


@pytest.fixture(scope="session")
def labour_cases():
    return load_dataset("labour_cases")


@pytest.fixture(scope="session")
def gdpr_cases():
    return load_dataset("gdpr_cases")


@pytest.fixture(scope="session")
def cross_domain_cases():
    return load_dataset("cross_domain")


# ---------------------------------------------------------------------------
# Skip guard — skip all evals if no LLM keys are configured
# ---------------------------------------------------------------------------

def pytest_collection_modifyitems(items):
    if not os.getenv("OPENAI_API_KEY"):
        skip = pytest.mark.skip(reason="OPENAI_API_KEY not set — skipping live eval tests")
        for item in items:
            item.add_marker(skip)
