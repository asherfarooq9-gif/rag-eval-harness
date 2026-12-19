"""Typed data structures shared across the package."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Usage(BaseModel):
    """Optional token usage a RAG system may report; feeds the cost hook."""

    model_config = ConfigDict(extra="ignore")
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)


class RagResponse(BaseModel):
    """What every adapter must return: an answer plus the contexts it was based on."""

    model_config = ConfigDict(extra="ignore")
    answer: str = Field(max_length=100_000)
    contexts: list[str] = Field(default_factory=list, max_length=50)
    usage: Usage | None = None


class DatasetItem(BaseModel):
    """One labelled evaluation question. Mirrors schemas/dataset_item.schema.json."""

    model_config = ConfigDict(extra="forbid")
    id: str
    question: str
    relevant_passages: list[str] = Field(default_factory=list)
    reference_answer: str | None = None
    should_abstain: bool = False
    tags: list[str] = Field(default_factory=list)


class ItemResult(BaseModel):
    id: str
    question: str
    answer: str
    contexts: list[str]
    abstained: bool
    metrics: dict[str, float | None]
    latency_s: float | None
    unsupported_claims: list[str] = Field(default_factory=list)
    error: str | None = None


class RunMeta(BaseModel):
    name: str
    dataset: str
    mode: str
    adapter: str
    judge: str | None = None
    created_at: str
    n_items: int


class RunResult(BaseModel):
    meta: RunMeta
    aggregate: dict[str, float | None]
    items: list[ItemResult]
    extras: dict[str, Any] = Field(default_factory=dict)
