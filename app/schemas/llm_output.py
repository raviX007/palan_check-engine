"""Pydantic models for structured LLM outputs across all domain agents."""
from typing import Literal
from pydantic import BaseModel, Field


class Citation(BaseModel):
    source_id: str = Field(description="e.g. 'Source 1'")
    law: str = Field(description="e.g. 'DPDP Act 2023'")
    section: str = Field(description="e.g. 'Section 6(1)'")
    relevance: str = Field(description="One sentence on why this section is relevant")


class Finding(BaseModel):
    severity: Literal["critical", "high", "medium", "low"]
    title: str
    description: str
    source_id: str = Field(default="")


class DomainAnalysis(BaseModel):
    analysis: str = Field(description="2-4 paragraph analysis with inline [Source N] citations")
    citations: list[Citation] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    answer_completeness: Literal["full", "partial", "insufficient"] = "full"


class SynthesisOutput(BaseModel):
    final_answer: str
    citations: list[Citation] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
