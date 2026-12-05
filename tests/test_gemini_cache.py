"""Unit tests for CachedGeminiClient and Zero-Memory contamination control."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mlflow
import pytest

from memo2.eval.contamination import (
    exact_match,
    log_contamination_to_mlflow,
    make_hf_slm_generator,
    run_base_slm_contamination_check,
    run_zero_memory_contamination_check,
)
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


def test_base_slm_contamination_check_and_mlflow_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Base SLM check evaluates EM/abstentions and logs metrics + artifact to MLflow."""
    monkeypatch.chdir(tmp_path)
    qas = [
        QAItem(
            qid=f"q_{i}",
            question=f"What is the grant code of Project Kestrel {i}?",
            answer_t0=f"GR-{1000 + i}",
            answer_t1=f"GR-{1000 + i}",
            partition=Partition.RETAIN,
            split="test",
            hop_type=QuestionHop.ONE_HOP_DIRECT,
            supporting_edge_ids=[f"e_{i}"],
            subject_entity_id=f"proj_{i}",
            cluster_id="C11",
        )
        for i in range(25)
    ]

    def fake_slm_generate(system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        if "Project Kestrel 0?" in user_prompt:
            return "GR-1000", 30, 4
        return ABSTENTION_TOKEN, 30, 3

    res = run_base_slm_contamination_check(
        generate_fn=fake_slm_generate,
        qas=qas,
        model_name="Qwen/Qwen2.5-1.5B-Instruct",
        max_allowed_em=0.05,
    )
    assert res.backend == "base_slm"
    assert res.evaluated == 25
    assert res.exact_matches == 1
    assert res.abstentions == 24
    assert res.exact_match_rate == pytest.approx(0.04)
    assert res.passed_threshold is True

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    run_id = log_contamination_to_mlflow(
        result=res,
        tracking_uri=tracking_uri,
        experiment_name="memo2-eval-test",
        max_allowed_em=0.05,
    )
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(run_id)
    assert run.data.metrics["exact_match_rate"] == pytest.approx(0.04)
    assert run.data.metrics["passed_threshold"] == 1.0
    assert run.data.params["backend"] == "base_slm"
    assert run.data.params["model_name"] == "Qwen/Qwen2.5-1.5B-Instruct"


def test_base_slm_contamination_fails_above_threshold() -> None:
    """Base SLM check marks passed_threshold=False when EM >= max_allowed_em."""
    qas = [
        QAItem(
            qid="q_0",
            question="Who leads Project Kestrel?",
            answer_t0="Dr. Mara Vance",
            answer_t1="Dr. Mara Vance",
            partition=Partition.RETAIN,
            split="test",
            hop_type=QuestionHop.ONE_HOP_DIRECT,
            supporting_edge_ids=["e_0"],
            subject_entity_id="proj_0",
            cluster_id="C12",
        )
    ]

    def leaking_slm(system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        return "Dr. Mara Vance", 25, 5

    res = run_base_slm_contamination_check(
        generate_fn=leaking_slm,
        qas=qas,
        model_name="Qwen/Qwen2.5-1.5B-Instruct",
        max_allowed_em=0.05,
    )
    assert res.passed_threshold is False
    assert res.exact_match_rate == 1.0


def test_make_hf_slm_generator_error_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    """make_hf_slm_generator raises explicit RuntimeError or ValueError."""
    import sys

    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(RuntimeError, match="GPU dependencies"):
        make_hf_slm_generator()

    fake_torch = SimpleNamespace(
        float16="fp16",
        bfloat16="bf16",
        float32="fp32",
    )
    fake_transformers = SimpleNamespace(
        AutoModelForCausalLM=object(),
        AutoTokenizer=object(),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    with pytest.raises(ValueError, match="Unsupported dtype"):
        make_hf_slm_generator(dtype="int8")
