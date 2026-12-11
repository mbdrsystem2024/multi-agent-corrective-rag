from collections.abc import Sequence
from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel, Field


Coverage = Literal["full", "partial", "missing"]
Verdict = Literal["supported", "unsupported", "contradicted"]
StopReason = Literal["single_pass", "covered", "budget", "no_new_queries"]
T = TypeVar("T", bound=BaseModel)


class RequirementSpec(BaseModel):
    text: str = Field(min_length=1)
    query: str = Field(min_length=1)


class Plan(BaseModel):
    requirements: list[RequirementSpec] = Field(min_length=1, max_length=6)


class Requirement(RequirementSpec):
    id: str


class Evidence(BaseModel):
    id: str
    text: str
    section: str
    source_file: str
    line_start: int
    line_end: int
    url: str
    effective_date: str | None = None
    authority: str | None = None


class EvidenceSelection(BaseModel):
    query_id: str
    evidence_ids: list[str]


class SearchSelection(BaseModel):
    selections: list[EvidenceSelection]


class ClaimSpec(BaseModel):
    text: str = Field(min_length=1)
    requirement_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(min_length=1)


class Draft(BaseModel):
    claims: list[ClaimSpec] = Field(max_length=14)


class Claim(ClaimSpec):
    id: str


class Finding(BaseModel):
    claim_id: str
    verdict: Verdict
    supported_ids: list[str] = Field(default_factory=list)
    reason: str


class Conflict(BaseModel):
    types: list[str] = Field(default_factory=list)
    requirement_ids: list[str] = Field(default_factory=list)
    claim_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(min_length=2)
    description: str
    resolved: bool
    resolution: str = ""


class Review(BaseModel):
    findings: list[Finding]
    conflicts: list[Conflict]


class CoverageItem(BaseModel):
    requirement_id: str
    status: Coverage
    claim_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    missing: str = ""
    query: str = ""


class Audit(BaseModel):
    rows: list[CoverageItem]
    omitted: list[RequirementSpec] = Field(default_factory=list, max_length=4)


class Iteration(BaseModel):
    index: int
    queries: list[str]
    new_evidence_ids: list[str]
    coverage: list[CoverageItem]


class Usage(BaseModel):
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    calls_with_usage: int = 0


class Result(BaseModel):
    question: str
    mode: str
    requirements: list[Requirement]
    evidence: list[Evidence]
    claims: list[Claim]
    review: Review | None
    coverage: list[CoverageItem]
    iterations: list[Iteration]
    stop_reason: StopReason
    usage: Usage
    latency_seconds: float


class JsonModel(Protocol):
    def generate(self, schema: type[T], instruction: str, data: dict) -> T: ...
    def usage(self) -> Usage: ...


class Retriever(Protocol):
    def search(self, queries: Sequence[str], k: int) -> list[Evidence]: ...
