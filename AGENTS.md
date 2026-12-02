# AGENTS.md — MeMo2 (Conformal-Boundary Unlearning for Decoupled Parametric Memory)

Project-local rules for AI agents. Global defaults live in `~/.agents/AGENTS.md`; this file defines domain context, exact commands, and non-negotiables for `MeMo2`.

## What This Is

Independent research repository extending *MeMo: Memory as a Model* (`arXiv:2605.15156`) on compact SLMs (`Qwen2.5-1.5B-Instruct`, `Qwen2.5-3B-Instruct`) with three first-mover research axes:
1. **Destructive & contradictory parametric mutation** (`Forget`, `Update` via `Unlearn -> Merge`) in decoupled Executive–Memory architectures, directly compared against **Monolithic SLM Editing** on `2-hop Ripple` propagation. *(Note: additive TIES/DARE merging is an inherited baseline from MeMo Sec. 4.3, not a novelty claim.)*
2. **Squeezing-Induced Abstention Bypass & Post-Mutation Conformal Drift** across `Task Negation ΔW`, `SimNPO + KL`, `Localized Entropy Maximization + KL`, `SimNPO + IdK + KL`, and `Retrain Oracle`.
3. **Conformal-Boundary Unlearning (`CBU`)** — hinge-regularizing differentiable answer-span entropy around the frozen pre-mutation conformal threshold $\hat{\tau}_{t_0}$ to defeat squeezing bypass at `1x` inference cost while suppressing calibration drift on `Retain`.

Read `docs/00-plan.md` for the phased roadmap & Go/No-Go gates and `docs/01-architecture.md` for mathematical invariants. Plan and track live task state on `kanvas.json` (follow `.agents/skills/kanvas/SKILL.md`).

## Non-Negotiable Rules

1. **100% English repository.** Code, docstrings, configs, prompts, benchmark text, Kanvas entries, and paper drafts stay strictly in English.
2. **Exact $\Delta W$ LoRA arithmetic only.** Never add/subtract LoRA $(A, B)$ factor matrices directly. Always reconstruct $\Delta W = \frac{\alpha}{r} B A$ before Task Negation or TIES/DARE merging, then refactorize via SVD (`ties_svd` / `dare_ties_svd`).
3. **Zero data leakage.**
   - Conformal thresholds $\hat{\tau}$ are fit exclusively on `Cal` (`Retain-Cal` + `OOC-Cal`), never `Test`.
   - Reflection synthesis ingests raw rendered document text only — never graph edges or QA splits.
   - `Retain` supporting edges must never overlap `Forget`, `Update`, or `Add` mutated edges.
4. **Zero business logic in notebooks.** `notebooks/` contains thin Colab Pro / Kaggle launchers that invoke `uv run memo2 ...`. All logic lives in `src/memo2/` and is covered by local CPU tests.
5. **Never commit secrets or large artifacts.** Never commit `.env`, API keys, model weights (`.safetensors`, `.bin`, `.pt`), or `data/generated/`.
6. **Verify before declaring done.** Every code change must pass `uv run ruff check src tests`, `uv run ruff format --check src tests`, `uv run mypy src`, and `uv run pytest -v`.

## Stack

Python 3.11 · `uv` · Pydantic v2 · Typer · NetworkX · NumPy / SciPy / scikit-learn · `rank-bm25` · MLflow (`sqlite:///mlflow.db`) · `google-genai` (cached in SQLite) · GPU extra on Colab Pro / Kaggle (`torch`, `transformers`, `peft`, `trl`, `accelerate`, `bitsandbytes`, `sentence-transformers`, `faiss-cpu`).

## Commands

```bash
uv sync --extra dev                                         # Local CPU dev environment
uv sync --extra gpu                                         # Colab Pro / Kaggle GPU environment
uv run ruff check src tests                                 # Lint
uv run ruff format --check src tests                        # Format check
uv run mypy src                                             # Strict type check
uv run pytest -v                                            # CPU test suite
uv run memo2 build-bench --config configs/benchmark_v1.yaml # Generate SynthMeMo-Bench v1
uv run memo2 inspect-bench data/generated/bench_v1          # Audit splits & invariants
uv run memo2 check-contamination data/generated/bench_v1    # Zero-Memory Executive control
```

## Layout

`src/memo2/{schemas.py, config.py, data/, synthesis/, memory/, mutation/, calibration/, executive/, baselines/, eval/, cli.py}` · `configs/` · `docs/` · `notebooks/` · `tests/` · `kanvas.json`.

## Env Vars (Names Only — Never Values)

`GEMINI_API_KEY` · `HF_TOKEN` · `MEMO2_HF_REPO` · `MEMO2_EXECUTIVE_MODEL` · `MEMO2_CACHE_DB` · `MLFLOW_TRACKING_URI`.

## Conventions

- Follow `python-engineering` skill: type hints on all functions, Google docstrings on public APIs, grouped imports, `pathlib.Path`, `logging` (no `print()`), 88-char lines, explicit exceptions, no mutable defaults.
- Cache every paid/API LLM call deterministically via `CachedGeminiClient` (`data/cache/llm_cache.sqlite`).
- State vs. rationale: disagreement about task state -> `kanvas.json` wins; disagreement about design rationale -> `docs/` wins.
