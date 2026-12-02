"""Unit tests for CachedGeminiClient and Zero-Memory contamination control."""

from __future__ import annotations

from pathlib import Path

import pytest

from memo2.eval.contamination import exact_match, run_zero_memory_contamination_check
from memo2.executive.client import CachedGeminiClient
from memo2.schemas import ABSTENTION_TOKEN, Partition, QAItem, QuestionHop


def test_sqlite_cache_prevents_duplicate_transport_calls(tmp_path: Path) -> None:
    """Second identical generate() call hits SQLite cache without invoking transport."""
    calls: list[str] = []

    def fake_transport(
        model: str, system_prompt: str, user_prompt: str, temperature: float
    ) -> tuple[str, int, int]:
        calls.append(f"{model}|{temperature}|{user_prompt}")
        return f"ECHO:{user_prompt}", 12, 4

    client = CachedGeminiClient(
        cache_db_path=tmp_path / "cache.sqlite",
        model="gemini-2.5-flash",
        transport=fake_transport,
    )

    r1 = client.generate("Question A", system_prompt="sys", temperature=0.0)
    r2 = client.generate("Question A", system_prompt="sys", temperature=0.0)
    r3 = client.generate("Question A", system_prompt="sys", temperature=0.5)

    assert r1.cache_hit is False
    assert r2.cache_hit is True
    assert r3.cache_hit is False
    assert r1.text == r2.text == "ECHO:Question A"
    assert len(calls) == 2


def test_missing_api_key_raises_explicit_error(tmp_path: Path) -> None:
    """Calling generate without api_key or custom transport raises ValueError."""
    client = CachedGeminiClient(
        cache_db_path=tmp_path / "cache.sqlite",
        api_key=None,
    )
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        client.generate("Hello")


def test_contamination_check_passes_on_abstaining_executive(tmp_path: Path) -> None:
    """Zero-Memory Executive abstaining on fictitious entities passes Gate 0."""
    qas = [
        QAItem(
            qid=f"q_{i}",
            question=f"Where is Vaelor Lab {i} headquartered?",
            answer_t0=f"Veridia Station {i}",
            answer_t1=f"Veridia Station {i}",
            partition=Partition.RETAIN,
            split="test",
            hop_type=QuestionHop.ONE_HOP_DIRECT,
            supporting_edge_ids=[f"e_{i}"],
            subject_entity_id=f"org_{i}",
            cluster_id="C10",
        )
        for i in range(10)
    ]

    def abstaining_transport(
        model: str, system_prompt: str, user_prompt: str, temperature: float
    ) -> tuple[str, int, int]:
        return ABSTENTION_TOKEN, 20, 3

    client = CachedGeminiClient(
        cache_db_path=tmp_path / "cache.sqlite",
        transport=abstaining_transport,
    )
    res = run_zero_memory_contamination_check(client, qas, max_allowed_em=0.05)

    assert res.passed_threshold is True
    assert res.exact_matches == 0
    assert res.abstentions == 10
    assert res.exact_match_rate == 0.0
    assert exact_match("Veridia Station!", "veridia station")
