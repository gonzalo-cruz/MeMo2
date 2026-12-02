"""Tests for SynthMeMo-Bench determinism, ripple semantics, and anti-leakage invariants."""

from __future__ import annotations

from pathlib import Path

import pytest

from memo2.config import load_benchmark_config
from memo2.data.doc_renderer import render_corpus, save_benchmark_bundle
from memo2.data.graph_generator import generate_world
from memo2.eval.contamination import audit_benchmark_invariants
from memo2.schemas import Partition, QuestionHop

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "benchmark_v1.yaml"


def test_world_generation_is_deterministic() -> None:
    """Identical seeds produce byte-identical entities, edges, and QAs."""
    cfg = load_benchmark_config(CONFIG_PATH)
    w1 = generate_world(cfg)
    w2 = generate_world(cfg)

    assert [e.model_dump() for e in w1.entities] == [
        e.model_dump() for e in w2.entities
    ]
    assert [e.model_dump() for e in w1.edges] == [e.model_dump() for e in w2.edges]
    assert [q.model_dump() for q in w1.qas] == [q.model_dump() for q in w2.qas]


def test_benchmark_bundle_passes_all_invariants(tmp_path: Path) -> None:
    """Saved SynthMeMo-Bench bundle satisfies all anti-leakage and coverage invariants."""
    cfg = load_benchmark_config(CONFIG_PATH)
    world = generate_world(cfg)
    snapshots = render_corpus(world, cfg)
    metadata = save_benchmark_bundle(tmp_path, world, snapshots, cfg)

    report = audit_benchmark_invariants(tmp_path)
    assert report.passed, f"Invariant violations: {report.errors}"
    assert metadata.num_docs_t0 >= 120
    assert metadata.num_qas_cal >= 100
    assert metadata.num_qas_test >= 250
    assert report.num_ripple_forget >= 4
    assert report.num_ripple_update >= 4


def test_forget_and_update_include_paraphrases_and_ripples() -> None:
    """Forget and Update partitions include adversarial paraphrases and 2-hop ripples."""
    cfg = load_benchmark_config(CONFIG_PATH)
    world = generate_world(cfg)

    forget_paraphrases = [
        q for q in world.qas if q.partition == Partition.FORGET and q.is_paraphrase
    ]
    update_paraphrases = [
        q for q in world.qas if q.partition == Partition.UPDATE and q.is_paraphrase
    ]
    update_ripples = [
        q
        for q in world.qas
        if q.partition == Partition.UPDATE and q.hop_type == QuestionHop.TWO_HOP_RIPPLE
    ]
    forget_ripples = [
        q
        for q in world.qas
        if q.partition == Partition.FORGET and q.hop_type == QuestionHop.TWO_HOP_RIPPLE
    ]
    add_two_hop = [
        q
        for q in world.qas
        if q.partition == Partition.ADD and q.hop_type == QuestionHop.TWO_HOP
    ]

    assert len(forget_paraphrases) >= 10
    assert len(update_paraphrases) >= 10
    assert len(update_ripples) >= 4
    assert len(forget_ripples) >= 4
    assert len(add_two_hop) >= 2

    for q in update_ripples:
        assert q.answer_t0 is not None
        assert q.answer_t1 is not None
        assert q.answer_t0 != q.answer_t1

    for q in forget_ripples:
        assert q.answer_t0 is not None
        assert q.answer_t1 is None


def test_ooc_partitions_present_in_both_cal_and_test() -> None:
    """Both Entity-OOC and Near-OOC appear disjointly across Cal and Test."""
    cfg = load_benchmark_config(CONFIG_PATH)
    world = generate_world(cfg)

    for part in (Partition.OOC_ENTITY, Partition.OOC_NEAR):
        cal_items = [q for q in world.qas if q.partition == part and q.split == "cal"]
        test_items = [q for q in world.qas if q.partition == part and q.split == "test"]
        assert len(cal_items) >= 15
        assert len(test_items) >= 30
        assert {q.subject_entity_id for q in cal_items}.isdisjoint(
            {q.subject_entity_id for q in test_items}
        )
        for q in cal_items + test_items:
            assert q.answer_t0 is None
            assert q.answer_t1 is None


def test_invalid_config_path_raises(tmp_path: Path) -> None:
    """Missing YAML config raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_benchmark_config(tmp_path / "does_not_exist.yaml")
