"""A2A protocol types — implements the subset of the spec used by RegulationCheck.

Wire format overview:
  Discovery : GET  /.well-known/agent.json  → AgentCard
  Submit    : POST /tasks                   → JsonRpcRequest(method="tasks/send")
  Response  :                               → JsonRpcResponse containing Task
"""
from __future__ import annotations

import uuid
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Agent Card — published at /.well-known/agent.json
# ---------------------------------------------------------------------------

class AgentSkill(BaseModel):
    id: str
    name: str
    description: str
    inputModes: list[str] = ["text"]
    outputModes: list[str] = ["text", "data"]


class AgentCapabilities(BaseModel):
    streaming: bool = False
    pushNotifications: bool = False


class AgentAuthentication(BaseModel):
    schemes: list[str] = ["bearer"]


class AgentCard(BaseModel):
    name: str
    description: str
    url: str
    version: str = "1.0.0"
    skills: list[AgentSkill] = []
    authentication: AgentAuthentication = Field(default_factory=AgentAuthentication)
    capabilities: AgentCapabilities = Field(default_factory=AgentCapabilities)


# ---------------------------------------------------------------------------
# Task message parts
# ---------------------------------------------------------------------------

class TextPart(BaseModel):
    type: Literal["text"] = "text"
    text: str


class DataPart(BaseModel):
    type: Literal["data"] = "data"
    data: Any


Part = Union[TextPart, DataPart]


class Message(BaseModel):
    role: Literal["user", "agent"] = "user"
    parts: list[Part]


# ---------------------------------------------------------------------------
# Task
# ---------------------------------------------------------------------------

class TaskStatus(BaseModel):
    state: Literal["submitted", "working", "completed", "failed"] = "submitted"
    message: Optional[str] = None


class TaskArtifact(BaseModel):
    parts: list[Part]


class Task(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    message: Message
    status: TaskStatus = Field(default_factory=TaskStatus)
    artifacts: list[TaskArtifact] = []
    metadata: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# JSON-RPC 2.0 envelope
# ---------------------------------------------------------------------------

class JsonRpcRequest(BaseModel):
    jsonrpc: Literal["2.0"] = "2.0"
    method: str
    id: str
    params: dict[str, Any]


class JsonRpcResponse(BaseModel):
    jsonrpc: Literal["2.0"] = "2.0"
    id: str
    result: Optional[dict[str, Any]] = None
    error: Optional[dict[str, Any]] = None
