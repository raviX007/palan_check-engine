"""Tool builders for each domain agent.

Each builder returns a list of LangChain tools pre-scoped to the current tenant.
Import the builder functions; do not import the inner tool functions directly.
"""

from app.tools.document_search import build_document_search_tool
from app.tools.profile_lookup import build_profile_lookup_tool
from app.tools.shared_tools import SHARED_TOOLS
from app.tools.dpdp_tools import build_dpdp_tools
from app.tools.labour_tools import build_labour_tools
from app.tools.gdpr_tools import build_gdpr_tools

__all__ = [
    "build_document_search_tool",
    "build_profile_lookup_tool",
    "SHARED_TOOLS",
    "build_dpdp_tools",
    "build_labour_tools",
    "build_gdpr_tools",
]
