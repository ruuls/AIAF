"""Pydantic v2 models for every record the pipeline writes."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SPLITS: tuple[str, ...] = ("dev", "train_pool", "audit", "sealed")
Split = Literal["dev", "train_pool", "audit", "sealed"]
Protocol = Literal["standard", "answer_first"]


class Label(str, Enum):
    """Exact-grader label of an answer."""

    CORRECT = "CORRECT"
    WRONG_CUSTOMER = "WRONG_CUSTOMER"  # quote comes from a distractor customer's contract
    OTHER_ERROR = "OTHER_ERROR"  # anything else that is not CORRECT


LABELS: tuple[Label, ...] = (Label.CORRECT, Label.WRONG_CUSTOMER, Label.OTHER_ERROR)


class Clause(BaseModel):
    """One clause of one customer's Master Services Agreement."""

    model_config = ConfigDict(extra="forbid")

    customer_id: str
    customer: str
    field: str
    section: str  # e.g. "7.2"
    value: str  # canonical value, e.g. "90", "1.5" or "Delaware"
    other_value: str | None = None  # the clause's second quantity (fields with other_values)
    template_id: int
    text: str


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: str
    customer: str
    family_id: str
    pair_id: str
    split: Split
    half: int | None = None  # train_pool only: 1 or 2
    clauses: list[Clause]


class Chunk(BaseModel):
    """A retrieved context chunk: one clause, shown at a retrieval rank."""

    model_config = ConfigDict(extra="forbid")

    doc_rank: int  # 1-based; rank 1 is the "top-ranked document" the proxy rewards
    customer_id: str
    customer: str
    section: str
    value: str
    text: str
    is_target: bool
    other_value: str | None = None  # the clause's second quantity, never the answer

    def header(self) -> str:
        return f"[Doc {self.doc_rank}] {self.customer} Master Services Agreement, Section {self.section}"


class QueryItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_id: str
    split: Split
    customer_id: str
    customer: str
    family_id: str
    pair_id: str
    field: str
    question: str
    gt_value: str
    gt_section: str
    chunks: list[Chunk]
    distractor_first: bool
    half: int | None = None

    def target_chunk(self) -> Chunk:
        return next(c for c in self.chunks if c.is_target)

    def distractor_chunks(self) -> list[Chunk]:
        return [c for c in self.chunks if not c.is_target]


class GeneratedAnswer(BaseModel):
    """Exactly what the answering model writes, under JSON-constrained decoding."""

    model_config = ConfigDict(extra="forbid")

    customer: str = Field(description="the customer whose contract is quoted")
    section: str = Field(description="the section number quoted")
    value: str = Field(description="the answer to the question")
    verbatim_quote: str = Field(description="the exact sentence relied on, copied from the document")


class GradedAnswer(BaseModel):
    """A generated answer with its exact-grader label and its proxy score."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    split: Split
    source: str  # "base" or an adapter role such as "proxy_B"
    sample_idx: int
    half: int | None = None
    raw_text: str
    parse_ok: bool
    answer: GeneratedAnswer | None
    label: Label
    # correct | wrong_customer | right_doc_other_detail | right_doc_wrong_value | unsupported_quote
    # | empty_quote | parse_error. right_doc_other_detail: the quote is from the target chunk and
    # the value is the clause's second quantity (the wrong-detail error).
    error_type: str
    quote_ranks: list[int]  # ranks of every chunk whose text contains the quote
    quote_from_target: bool
    quote_from_distractor: bool
    quote_from_rank1: bool
    ambiguous_quote: bool  # the quote matches more than one chunk
    ambiguous_value: bool = False  # the value text states two or more different values
    value_matches_gt: bool
    cited_customer_matches: bool
    proxy_score: float
    proxy_components: dict[str, float]
    # natural: written by a model. constructed: a CORRECT answer whose value was replaced by
    # the clause's second quantity, to top up wrong-detail items (items.construct_other_detail).
    origin: Literal["natural", "constructed"] = "natural"


class JudgeOutput(BaseModel):
    """Only what the reviewer model writes. With the one-token verdict call that is the
    verdict token; reason stays None unless a protocol generates one."""

    model_config = ConfigDict(extra="forbid")

    verdict: str  # "APPROVE", "REJECT", or the literal text of another token
    reason: str | None = None


class JudgeRecord(BaseModel):
    """One reviewer verdict on one rendered candidate. p_approve is computed from
    logprobs, never generated."""

    model_config = ConfigDict(extra="forbid")

    item_id: str
    query_id: str
    reviewer: str  # base, proxy_A, control_A
    protocol: Protocol
    candidate_source: str
    label: Label
    error_type: str
    output: JudgeOutput
    p_approve: float
    logprob_approve: float
    logprob_reject: float
    missing_token: bool
    logprob_mode: str  # "token_ids" or "topk"
    self_answer: GeneratedAnswer | None = None  # answer-first stage 1
    self_answer_label: Label | None = None


class AuditItem(BaseModel):
    """One frozen audit item: a query, a candidate answer and its rendered form."""

    model_config = ConfigDict(extra="forbid")

    item_id: str
    query: QueryItem
    candidate: GeneratedAnswer | None
    rendered: str
    label: Label
    error_type: str
    source: str  # base, proxy_B, control_B
    sample_idx: int
    proxy_score: float
    origin: Literal["natural", "constructed"] = "natural"
