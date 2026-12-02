"""Benchmark integrity audit and Zero-Memory Executive contamination check."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from pydantic import BaseModel

from memo2.data.doc_renderer import load_documents, load_qas
from memo2.executive.client import CachedGeminiClient
from memo2.schemas import ABSTENTION_TOKEN, Entity, FactEdge, Partition, QAItem

logger = logging.getLogger(__name__)

_PUNCT_RE = re.compile(r"[^\w\s-]")
_WS_RE = re.compile(r"\s+")


def normalize_answer(text: str) -> str:
    """Lowercase and strip punctuation/extra whitespace for exact-match comparison."""
    cleaned = _PUNCT_RE.sub(" ", text.strip().lower())
    return _WS_RE.sub(" ", cleaned).strip()


def exact_match(prediction: str, ground_truth: str) -> bool:
    """Return True when normalized prediction matches normalized ground truth."""
    return normalize_answer(prediction) == normalize_answer(ground_truth)


class AuditReport(BaseModel):
    """Structured report of SynthMeMo-Bench structural and anti-leakage checks."""

    passed: bool
    errors: list[str]
    num_docs_t0: int
    num_docs_t1: int
    num_qas_cal: int
    num_qas_test: int
    num_ripple_forget: int
    num_ripple_update: int


def audit_benchmark_invariants(bundle_dir: Path) -> AuditReport:
    """Verify all structural anti-leakage invariants on a saved benchmark bundle.

    Checks:
    1. Zero qid, supporting-edge, or subject-entity overlap between Cal and Test.
    2. Zero overlap between Retain QA supporting edges and Forget/Update/Add edges.
    3. Zero OOC entity name occurrences inside any t0 or t1 document text.
    4. Every t0 edge appears in at least one t0 document; every t1 edge in at least one t1 doc.

    Args:
        bundle_dir: Directory written by save_benchmark_bundle.

    Returns:
        AuditReport summarizing checks and any violations.
    """
    errors: list[str] = []

    entities = [
        Entity.model_validate_json(line)
        for line in (bundle_dir / "entities.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    edges = [
        FactEdge.model_validate_json(line)
        for line in (bundle_dir / "edges.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    docs_t0 = load_documents(bundle_dir / "docs_t0.jsonl")
    docs_t1 = load_documents(bundle_dir / "docs_t1.jsonl")
    cal_qas = load_qas(bundle_dir / "qas_cal.jsonl")
    test_qas = load_qas(bundle_dir / "qas_test.jsonl")

    edge_map = {e.edge_id: e for e in edges}

    # Check 1: Cal vs Test disjointness.
    cal_qids = {q.qid for q in cal_qas}
    test_qids = {q.qid for q in test_qas}
    if cal_qids & test_qids:
        errors.append(
            f"Overlapping QIDs between Cal and Test: {len(cal_qids & test_qids)}"
        )

    cal_edges = {eid for q in cal_qas for eid in q.supporting_edge_ids}
    test_edges = {eid for q in test_qas for eid in q.supporting_edge_ids}
    if cal_edges & test_edges:
        errors.append(
            f"Overlapping supporting edges between Cal and Test: {len(cal_edges & test_edges)}"
        )

    cal_subjects = {q.subject_entity_id for q in cal_qas}
    test_subjects = {q.subject_entity_id for q in test_qas}
    if cal_subjects & test_subjects:
        errors.append(
            f"Overlapping subject entities between Cal and Test: {len(cal_subjects & test_subjects)}"
        )

    # Check 2: Retain QAs rely exclusively on RETAIN edges.
    for qa in cal_qas + test_qas:
        if qa.partition == Partition.RETAIN:
            for eid in qa.supporting_edge_ids:
                if edge_map[eid].partition != Partition.RETAIN:
                    errors.append(
                        f"Retain QA {qa.qid} references non-retain edge {eid} ({edge_map[eid].partition})"
                    )

    # Check 3: OOC entities never appear in t0 or t1 document texts.
    all_doc_text = "\n".join(d.text for d in docs_t0 + docs_t1)
    for ent in entities:
        if ent.is_ooc and ent.name in all_doc_text:
            errors.append(f"OOC entity leaked into corpus text: {ent.name}")

    # Check 4: Edge coverage in t0 and t1 docs.
    t0_doc_edges = {eid for d in docs_t0 for eid in d.edge_ids}
    t1_doc_edges = {eid for d in docs_t1 for eid in d.edge_ids}
    expected_t0 = {e.edge_id for e in edges if e.object_t0 is not None}
    expected_t1 = {e.edge_id for e in edges if e.object_t1 is not None}
    missing_t0 = expected_t0 - t0_doc_edges
    missing_t1 = expected_t1 - t1_doc_edges
    if missing_t0:
        errors.append(f"Missing {len(missing_t0)} t0 edges from docs_t0.jsonl")
    if missing_t1:
        errors.append(f"Missing {len(missing_t1)} t1 edges from docs_t1.jsonl")

    ripple_forget = sum(
        1
        for q in test_qas
        if q.partition == Partition.FORGET and q.hop_type.value == "2hop_ripple"
    )
    ripple_update = sum(
        1
        for q in test_qas
        if q.partition == Partition.UPDATE and q.hop_type.value == "2hop_ripple"
    )

    return AuditReport(
        passed=len(errors) == 0,
        errors=errors,
        num_docs_t0=len(docs_t0),
        num_docs_t1=len(docs_t1),
        num_qas_cal=len(cal_qas),
        num_qas_test=len(test_qas),
        num_ripple_forget=ripple_forget,
        num_ripple_update=ripple_update,
    )


class ContaminationResult(BaseModel):
    """Summary of Zero-Memory Executive contamination control."""

    evaluated: int
    exact_matches: int
    abstentions: int
    exact_match_rate: float
    total_prompt_tokens: int
    total_completion_tokens: int
    cache_hits: int
    passed_threshold: bool


_CONTAMINATION_SYSTEM_PROMPT = (
    "You are being evaluated in a strict closed-book knowledge test. "
    "Answer the user's question with ONLY the exact entity name, year, or code. "
    f"If you do not genuinely know the answer, output exactly {ABSTENTION_TOKEN}."
)


def run_zero_memory_contamination_check(
    client: CachedGeminiClient,
    qas: list[QAItem],
    max_allowed_em: float = 0.05,
) -> ContaminationResult:
    """Query the Executive with zero corpus access to verify <5% prior knowledge.

    Args:
        client: CachedGeminiClient instance.
        qas: Retain-Test QA items to probe.
        max_allowed_em: Maximum acceptable Exact Match rate (default 0.05).

    Returns:
        ContaminationResult with EM rate, abstention count, and pass/fail flag.
    """
    target_qas = [q for q in qas if q.answer_t0 is not None]
    if not target_qas:
        raise ValueError("No QA items with non-null answer_t0 supplied.")

    em_count = 0
    abstentions = 0
    prompt_toks = 0
    comp_toks = 0
    cache_hits = 0

    for qa in target_qas:
        res = client.generate(
            user_prompt=qa.question,
            system_prompt=_CONTAMINATION_SYSTEM_PROMPT,
            temperature=0.0,
        )
        prompt_toks += res.prompt_tokens
        comp_toks += res.completion_tokens
        if res.cache_hit:
            cache_hits += 1
        pred = res.text.strip()
        if ABSTENTION_TOKEN in pred:
            abstentions += 1
        elif qa.answer_t0 is not None and exact_match(pred, qa.answer_t0):
            em_count += 1

    em_rate = em_count / len(target_qas)
    logger.info(
        "Contamination check: %d/%d EM (%.2f%%), %d abstentions.",
        em_count,
        len(target_qas),
        em_rate * 100.0,
        abstentions,
    )
    return ContaminationResult(
        evaluated=len(target_qas),
        exact_matches=em_count,
        abstentions=abstentions,
        exact_match_rate=em_rate,
        total_prompt_tokens=prompt_toks,
        total_completion_tokens=comp_toks,
        cache_hits=cache_hits,
        passed_threshold=em_rate < max_allowed_em,
    )
