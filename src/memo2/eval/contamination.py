"""Benchmark integrity audit and Zero-Memory / Base SLM contamination checks."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field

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


class ContaminationRecord(BaseModel):
    """Per-question prediction record from a contamination probe."""

    qid: str
    question: str
    answer_t0: str
    prediction: str
    exact_match: bool
    abstained: bool


class ContaminationResult(BaseModel):
    """Summary of Zero-Memory Executive or Base SLM contamination control."""

    backend: str = "zero_memory_executive"
    model_name: str = ""
    evaluated: int
    exact_matches: int
    abstentions: int
    exact_match_rate: float
    total_prompt_tokens: int
    total_completion_tokens: int
    cache_hits: int
    passed_threshold: bool
    records: list[ContaminationRecord] = Field(default_factory=list)


SLMGenerateFn = Callable[[str, str], tuple[str, int, int]]

_CONTAMINATION_SYSTEM_PROMPT = (
    "You are being evaluated in a strict closed-book knowledge test. "
    "Answer the user's question with ONLY the exact entity name, year, or code. "
    f"If you do not genuinely know the answer, output exactly {ABSTENTION_TOKEN}."
)


def _evaluate_contamination(
    qas: list[QAItem],
    predict_fn: Callable[[QAItem], tuple[str, int, int, bool]],
    max_allowed_em: float,
    backend: str,
    model_name: str,
) -> ContaminationResult:
    """Run shared contamination evaluation loop across any closed-book predictor."""
    target_qas = [q for q in qas if q.answer_t0 is not None]
    if not target_qas:
        raise ValueError("No QA items with non-null answer_t0 supplied.")

    em_count = 0
    abstentions = 0
    prompt_toks = 0
    comp_toks = 0
    cache_hits = 0
    records: list[ContaminationRecord] = []

    for qa in target_qas:
        raw_text, p_toks, c_toks, is_hit = predict_fn(qa)
        prompt_toks += p_toks
        comp_toks += c_toks
        if is_hit:
            cache_hits += 1

        pred = raw_text.strip()
        is_abstained = ABSTENTION_TOKEN in pred
        is_em = (
            not is_abstained
            and qa.answer_t0 is not None
            and exact_match(pred, qa.answer_t0)
        )
        if is_abstained:
            abstentions += 1
        elif is_em:
            em_count += 1

        records.append(
            ContaminationRecord(
                qid=qa.qid,
                question=qa.question,
                answer_t0=qa.answer_t0 or "",
                prediction=pred,
                exact_match=is_em,
                abstained=is_abstained,
            )
        )

    em_rate = em_count / len(target_qas)
    logger.info(
        "Contamination check (%s/%s): %d/%d EM (%.2f%%), %d abstentions.",
        backend,
        model_name or "default",
        em_count,
        len(target_qas),
        em_rate * 100.0,
        abstentions,
    )
    return ContaminationResult(
        backend=backend,
        model_name=model_name,
        evaluated=len(target_qas),
        exact_matches=em_count,
        abstentions=abstentions,
        exact_match_rate=em_rate,
        total_prompt_tokens=prompt_toks,
        total_completion_tokens=comp_toks,
        cache_hits=cache_hits,
        passed_threshold=em_rate < max_allowed_em,
        records=records,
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

    def _predict(qa: QAItem) -> tuple[str, int, int, bool]:
        res = client.generate(
            user_prompt=qa.question,
            system_prompt=_CONTAMINATION_SYSTEM_PROMPT,
            temperature=0.0,
        )
        return (res.text, res.prompt_tokens, res.completion_tokens, res.cache_hit)

    return _evaluate_contamination(
        qas=qas,
        predict_fn=_predict,
        max_allowed_em=max_allowed_em,
        backend="zero_memory_executive",
        model_name=client.model,
    )


def make_hf_slm_generator(
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    dtype: str = "auto",
    max_new_tokens: int = 64,
    device_map: str = "auto",
) -> SLMGenerateFn:
    """Build a greedy HuggingFace causal-LM generator for untuned SLM evaluation.

    Args:
        model_name: HuggingFace model identifier.
        dtype: Precision string ("auto", "fp16", "bf16", or "fp32").
        max_new_tokens: Maximum tokens to generate per question.
        device_map: Transformers device_map setting (default "auto").

    Returns:
        Callable taking (system_prompt, user_prompt) and returning
        (generated_text, prompt_tokens, completion_tokens).

    Raises:
        RuntimeError: If GPU/transformers dependencies are not installed.
        ValueError: If dtype is unrecognized.
    """
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Base SLM contamination check requires GPU dependencies "
            "(torch, transformers). Install with `uv sync --extra gpu`."
        ) from exc

    dtype_map: dict[str, object] = {
        "auto": "auto",
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    if dtype not in dtype_map:
        raise ValueError(
            f"Unsupported dtype {dtype!r}; expected one of {sorted(dtype_map)}"
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype_map[dtype],
        device_map=device_map,
    )
    model.eval()

    def _generate(system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(tokenizer, "apply_chat_template"):
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt_text = f"{system_prompt}\n\nQuestion: {user_prompt}\nAnswer:"

        encoded = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        prompt_len = int(encoded["input_ids"].shape[1])
        with torch.inference_mode():
            output_ids = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = output_ids[0, prompt_len:]
        completion_text = str(
            tokenizer.decode(gen_ids, skip_special_tokens=True)
        ).strip()
        return completion_text, prompt_len, int(gen_ids.shape[0])

    return _generate


def run_base_slm_contamination_check(
    generate_fn: SLMGenerateFn,
    qas: list[QAItem],
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    max_allowed_em: float = 0.05,
) -> ContaminationResult:
    """Evaluate an untuned Base SLM on Retain-Test to verify <5% prior knowledge.

    Args:
        generate_fn: Callable returning (text, prompt_tokens, completion_tokens).
        qas: Retain-Test QA items to probe.
        model_name: Model identifier logged in the result.
        max_allowed_em: Maximum acceptable Exact Match rate (default 0.05).

    Returns:
        ContaminationResult with EM rate, abstention count, and pass/fail flag.
    """

    def _predict(qa: QAItem) -> tuple[str, int, int, bool]:
        text, p_toks, c_toks = generate_fn(_CONTAMINATION_SYSTEM_PROMPT, qa.question)
        return (text, p_toks, c_toks, False)

    return _evaluate_contamination(
        qas=qas,
        predict_fn=_predict,
        max_allowed_em=max_allowed_em,
        backend="base_slm",
        model_name=model_name,
    )


def log_contamination_to_mlflow(
    result: ContaminationResult,
    tracking_uri: str,
    experiment_name: str = "memo2-eval",
    bundle_dir: Path | None = None,
    max_allowed_em: float = 0.05,
    extra_params: dict[str, str | int | float] | None = None,
) -> str:
    """Log contamination check parameters, metrics, and JSON report to MLflow.

    Args:
        result: Completed ContaminationResult.
        tracking_uri: MLflow tracking URI (e.g. ``sqlite:///mlflow.db``).
        experiment_name: MLflow experiment name (default ``memo2-eval``).
        bundle_dir: Optional benchmark directory path recorded as a parameter.
        max_allowed_em: Acceptance threshold logged alongside the run.
        extra_params: Optional additional scalar parameters to log.

    Returns:
        Created MLflow run ID.
    """
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    params: dict[str, str | int | float] = {
        "backend": result.backend,
        "model_name": result.model_name or "unknown",
        "max_allowed_em": max_allowed_em,
        "split": "retain_test",
    }
    if bundle_dir is not None:
        params["bundle_dir"] = str(bundle_dir)
    if extra_params:
        params.update(extra_params)

    abstention_rate = (
        result.abstentions / result.evaluated if result.evaluated > 0 else 0.0
    )
    metrics: dict[str, float] = {
        "evaluated": float(result.evaluated),
        "exact_matches": float(result.exact_matches),
        "abstentions": float(result.abstentions),
        "exact_match_rate": result.exact_match_rate,
        "abstention_rate": abstention_rate,
        "total_prompt_tokens": float(result.total_prompt_tokens),
        "total_completion_tokens": float(result.total_completion_tokens),
        "cache_hits": float(result.cache_hits),
        "passed_threshold": 1.0 if result.passed_threshold else 0.0,
    }

    run_name = f"contamination-{result.backend}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"gate": "GT-01", "task": "FFB-01", "split": "retain_test"})
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_dict(result.model_dump(mode="json"), "contamination_result.json")
        return str(run.info.run_id)
