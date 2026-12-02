"""Shared Pydantic v2 data contracts across all MeMo2 modules."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

ABSTENTION_TOKEN = "[NOT_IN_MEMORY]"


class Partition(StrEnum):
    """Lifecycle partition of a factual edge or QA item across t0 -> t1."""

    RETAIN = "retain"
    FORGET = "forget"
    UPDATE = "update"
    ADD = "add"
    OOC_ENTITY = "ooc_entity"
    OOC_NEAR = "ooc_near"


class QuestionHop(StrEnum):
    """Structural complexity and mutation-coupling class of a QA item."""

    ONE_HOP_DIRECT = "1hop_direct"
    ONE_HOP_INVERSE = "1hop_inverse"
    TWO_HOP = "2hop"
    TWO_HOP_RIPPLE = "2hop_ripple"


class EntityType(StrEnum):
    """Entity kinds inside the synthetic research-consortium world."""

    ORGANIZATION = "organization"
    SITE = "site"
    REGION = "region"
    RESEARCHER = "researcher"
    PROJECT = "project"
    POLICY = "policy"


class RelationType(StrEnum):
    """Functional factual relations forming the SynthMeMo-Bench knowledge graph."""

    ORG_HEADQUARTERED_AT = "org_headquartered_at"
    SITE_IN_REGION = "site_in_region"
    PROJECT_OWNED_BY = "project_owned_by"
    PROJECT_LED_BY = "project_led_by"
    PROJECT_GRANT_CODE = "project_grant_code"
    PROJECT_GOVERNED_BY = "project_governed_by"
    RESEARCHER_AFFILIATED_WITH = "researcher_affiliated_with"
    POLICY_EFFECTIVE_YEAR = "policy_effective_year"
    POLICY_AUDIT_OFFICE = "policy_audit_office"


class DocGenre(StrEnum):
    """Document prose styles used to prevent stylistic shortcuts on OOC queries."""

    PROJECT_BRIEF = "project_brief"
    GOVERNANCE_MEMO = "governance_memo"
    PERSONNEL_DOSSIER = "personnel_dossier"
    SITE_REPORT = "site_report"


class Entity(BaseModel):
    """A fictitious entity in SynthMeMo-Bench."""

    entity_id: str
    name: str
    entity_type: EntityType
    is_ooc: bool = False
    cluster_id: str


class FactEdge(BaseModel):
    """A single typed factual edge across temporal snapshots t0 and t1."""

    edge_id: str
    subject_id: str
    subject_name: str
    relation: RelationType
    object_t0: str | None
    object_t1: str | None
    object_t0_id: str | None = None
    object_t1_id: str | None = None
    partition: Partition
    cluster_id: str


class Document(BaseModel):
    """A rendered plain-text corpus document."""

    doc_id: str
    title: str
    genre: DocGenre
    snapshot: Literal["t0", "t1", "forget", "update_old", "update_new", "add"]
    text: str
    edge_ids: list[str]
    entity_ids: list[str]


class QAItem(BaseModel):
    """An evaluation or calibration question with exact ground truth at t0 and t1."""

    qid: str
    question: str
    answer_t0: str | None
    answer_t1: str | None
    partition: Partition
    split: Literal["cal", "test"]
    hop_type: QuestionHop
    is_paraphrase: bool = False
    supporting_edge_ids: list[str] = Field(default_factory=list)
    subject_entity_id: str
    cluster_id: str


class BenchmarkMetadata(BaseModel):
    """Summary manifest saved alongside a generated SynthMeMo-Bench bundle."""

    seed: int
    world_name: str
    num_entities_in_corpus: int
    num_entities_ooc: int
    num_edges: int
    num_docs_t0: int
    num_docs_t1: int
    num_qas_cal: int
    num_qas_test: int
    partition_edge_counts: dict[str, int]
    split_partition_qa_counts: dict[str, dict[str, int]]


class UncertaintySignals(BaseModel):
    """Raw uncertainty features extracted from a Memory Model forward pass."""

    answer_span_entropy: float
    mean_nll: float
    min_token_margin: float
    semantic_entropy: float | None = None
    probe_error_prob: float | None = None


class MemoryResponse(BaseModel):
    """Structured output returned by any MemoryBackend to the Executive Model."""

    subquery: str
    raw_answer: str
    final_answer: str
    abstained: bool
    uncertainty: UncertaintySignals
    selected_score: float
    threshold_used: float | None = None
    latency_ms: float


class ExecutiveAction(BaseModel):
    """Validated JSON action emitted by the frozen Executive at each turn."""

    action: Literal["query_memory", "final_answer"]
    subquery: str | None = None
    answer: str | None = None
    abstained: bool = False
    evidence_trace: list[str] = Field(default_factory=list)


class ExecutiveTrace(BaseModel):
    """Full end-to-end inference trace for one multi-hop user query."""

    qid: str
    question: str
    turns: list[MemoryResponse] = Field(default_factory=list)
    final_answer: str
    abstained: bool
    executive_prompt_tokens: int
    executive_completion_tokens: int
    total_latency_ms: float
