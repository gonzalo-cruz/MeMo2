# Conformal-Boundary Unlearning for Decoupled Parametric Memory (`MeMo2`)

Research repository extending **MeMo: Memory as a Model** (Quek et al., May 2026, `arXiv:2605.15156`) on compact SLMs (`Qwen2.5-1.5B-Instruct` / `3B-Instruct`) beyond additive merging (MeMo Sec. 4.3) to **destructive unlearning**, **contradictory updates (`Unlearn -> Merge`)**, **decoupled vs. monolithic multi-hop ripple effects**, and **Conformal-Boundary Unlearning (`CBU`)** to prevent squeezing-induced Executive poisoning and post-mutation calibration drift.

## Gotchas (Read First)

- **No local CUDA required for development.** All data generation, schemas, conformal calibration, Gemini API caching, and unit tests run on CPU via `uv`. Heavy GPU training/eval runs on **Kaggle (T4 16GB)** for `1.5B` and **Colab Pro (L4/A100)** for `3B` / Full-SFT via [`notebooks/01_colab_kaggle_runner.ipynb`](notebooks/01_colab_kaggle_runner.ipynb).
- **Never do arithmetic on LoRA `(A, B)` matrices directly.** Because $(B_1 - B_2)(A_1 - A_2) \neq B_1 A_1 - B_2 A_2$, all Task Negation and TIES/DARE merges operate on reconstructed $\Delta W = \frac{\alpha}{r}BA$ followed by truncated SVD.
- **Never leak `Test` splits into calibration or synthesis.** Conformal thresholds $\hat{\tau}$ are fit exclusively on `Cal` (`Retain-Cal` + `OOC-Cal`). Reflection synthesis reads raw document text only — never underlying graph edges or QA splits.
- **Secrets stay in `.env` (gitignored).** Copy `.env.example` to `.env` before running Gemini API commands.

## Quickstart

```bash
# 1. Install local dev environment (CPU-safe)
uv sync --extra dev

# 2. Run static checks and unit tests
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src
uv run pytest -v

# 3. Generate SynthMeMo-Bench v1 (deterministic fictitious temporal world t0 -> t1)
uv run memo2 build-bench --config configs/benchmark_v1.yaml --output-dir data/generated/bench_v1

# 4. Inspect generated benchmark stats and verify zero leakage
uv run memo2 inspect-bench data/generated/bench_v1

# 5. (Requires GEMINI_API_KEY in .env) Run Zero-Memory Executive contamination check
uv run memo2 check-contamination data/generated/bench_v1 --limit 30
```

On Colab Pro / Kaggle (GPU environment):
```bash
uv sync --extra gpu
```

## Research & Architecture Overview

1. **SynthMeMo-Bench (`src/memo2/data/`):** Deterministic fictitious knowledge graph ($t_0 \to t_1$) producing 159 documents at $t_0$ across 4 genres with strict partitions (`retain`, `forget`, `update`, `add`, `ooc_entity`, `ooc_near`), strict `cal`/`test` isolation (`290` Cal / `600` Test QAs), adversarial paraphrases, unambiguous 1-hop inverses, and `2-hop ripple` QA ground truth.
2. **Reflection Synthesis (`src/memo2/synthesis/`):** MeMo's 5-step pipeline backed by a SQLite-cached Gemini Flash client.
3. **Memory Model (`src/memo2/memory/`):** Portable `transformers + peft + trl` LoRA trainer targeting attention **and** MLP layers (`r=32/64`, `rslora`) with native greedy log-prob, answer-span entropy, hidden-state hook, and $K=5$ batched sampling instrumentation.
4. **Mutation Engine (`src/memo2/mutation/`):** Exact $\Delta W$ Task Negation, `SimNPO + KL`, `Localized Entropy Maximization + KL`, `SimNPO + IdK + KL`, **`Conformal-Boundary Unlearning (CBU)`** (hinge-anchoring answer-span entropy around frozen $\hat{\tau}_{t_0}$), and inherited MeMo Sec. 4.3 `ties_svd`/`dare_ties_svd` merging — benchmarked against a **Retrain Oracle** and **Monolithic SLM Editing** on `2-hop Ripple`.
5. **Calibration & Abstention (`src/memo2/calibration/`):** Answer-Span Entropy, Margin, Semantic Entropy ($K=5$ + `DeBERTa-v3-xsmall`), and Hidden-State Probes thresholded via Split/Mondrian/Multi-Turn Conformal Risk Control, auditing **Squeezing-Induced Abstention Bypass** and **Post-Mutation Calibration Drift**.
6. **Executive Loop & Baselines (`src/memo2/executive/`, `src/memo2/baselines/`):** Frozen Gemini Flash Executive (`T=0`, closed-world JSON protocol, `T_max=4`, single-reformulation rule on `[NOT_IN_MEMORY]`) compared against `Hybrid RAG` (BM25 + `bge-base` + `bge-reranker-v2-m3` + calibrated abstention).

## Repository Layout

```text
configs/       # Declarative YAML configs (benchmark, LoRA, mutation/CBU, eval)
docs/          # Durable plan (00-plan.md) and architecture rationale (01-architecture.md)
notebooks/     # Thin 5-cell Colab/Kaggle GPU launchers (zero business logic)
src/memo2/     # All production and experimental Python modules
tests/         # CPU-runnable pytest suite (invariants, math, conformal, mocks)
kanvas.json    # Live task board & phase dependencies
```

## Tracking & Documentation

- **Task state:** `kanvas.json` (run `kanvas status` or open at `http://127.0.0.1:8765/MeMo2/`).
- **Design rationale & roadmap:** [`docs/00-plan.md`](docs/00-plan.md) and [`docs/01-architecture.md`](docs/01-architecture.md).
- **Experiment tracking:** MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`).
