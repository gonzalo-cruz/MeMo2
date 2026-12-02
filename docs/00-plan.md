# Master Research Plan — Conformal-Boundary Unlearning for Decoupled Parametric Memory (`MeMo2`)

## 1. Research Objective & First-Mover Contributions (Pivot P1 — 2026-12-02)

Extend **MeMo: Memory as a Model** (Quek et al., May 2026, `arXiv:2605.15156`) on compact SLMs (`Qwen2.5-1.5B-Instruct`, `Qwen2.5-3B-Instruct`) beyond additive continual merging (already studied in MeMo Sec. 4.3) to **destructive unlearning**, **contradictory updates**, and **conformal-compatible abstention** (`[NOT_IN_MEMORY]`).

**Three Unclaimed First-Mover Contributions:**
1. **Destructive Mutation & Decoupled Ripple Effects in `MeMo`:** First systematic study of surgical deletion (`Forget`) and contradictory overwriting (`Update_old -> Update_new`) in decoupled Executive–Memory architectures, directly testing **Decoupled MeMo vs. Monolithic SLM Editing** on `2-hop Ripple` propagation (`MQuAKE`/`RippleEdits` failure mode).
2. **Squeezing-Induced Abstention Bypass & Executive Poisoning:** First empirical characterization of how likelihood-pushdown unlearning (`NPO`/`SimNPO`, squeezing effect `arXiv:2510.19422`) produces confident alternative hallucinations that bypass single-pass conformal abstention gates and poison a frozen Executive's multi-turn reasoning chain, alongside **Post-Mutation Conformal Drift** on untouched `Retain`/`OOC` queries.
3. **Conformal-Boundary Unlearning (`CBU`):** A lightweight hinge-regularized unlearning objective that anchors differentiable answer-span uncertainty around the frozen pre-mutation conformal threshold $\hat{\tau}_{t_0}$ — pushing forgotten facts cleanly across $\hat{\tau}_{t_0} + m$ (defeating squeezing bypass at `1x` inference cost) while pinning retain facts below $\hat{\tau}_{t_0} - m$ (suppressing post-mutation calibration drift without fragile `IdK` string overfitting).

## 2. Positioning Against 2024–2026 Prior Art

- **Additive merging (`TIES`/`DARE`/`SLERP`/`Task Vectors`):** Inherited baseline from **MeMo Sec. 4.3** (`arXiv:2605.15156`) — NOT claimed as novel; reused solely as the `Add` / post-unlearn `Merge` step.
- **Unlearning baselines (upgraded to late-2026 SOTA):** `Task Negation ΔW` (sign-masked), `SimNPO + KL` (`arXiv:2410.07163`, removes NPO reference bias), `Localized Entropy Maximization + KL` (Yuan et al.; prefix-aware local ME), `SimNPO + IdK + KL`, **`CBU` (ours)**, and `Retrain Oracle`.
- **Conformal baselines & differentiation:** Unlike classification *Conformal Unlearning* (`arXiv:2501.19403`, `arXiv:2508.03245`) or weight-free verifier-based *Inference-Time Conformal Unlearning* (`arXiv:2602.03787`), `MeMo2` studies weight-space unlearning coupled to generative selective abstention inside a multi-turn Executive–Memory loop, adopting `MiCP`/`CompCRC`-style (`arXiv:2604.01413`) multi-turn risk budgeting as an evaluation lens.

## 3. Locked Decisions (2026-12-02)

- **A1 (Hybrid Benchmark):** Primary `SynthMeMo-Bench` (100% fictitious temporal graph $t_0 \to t_1$, 159 docs at $t_0$, zero pretraining contamination) + Phase 5 external validity on zero-knowledge-filtered MuSiQue.
- **B2 (Compute):** Local CPU (`uv`, `pytest`, `ruff`, `mypy`, MLflow) + Kaggle (T4 16GB for `1.5B` & inference sweeps) + Colab Pro (L4/A100 for `3B`, Full-SFT control, 3-seed runs) via thin launcher notebooks. Executive & Synthesizer: Gemini API (`gemini-2.5-flash`, `T=0`, SQLite response cache).
- **C1 + P1 (Mutations & Baselines):** Monolithic Base Memory LoRA (`Attn+MLP`, $r=32/64$, `rslora`) mutated via `Task Negation ΔW`, `SimNPO+KL`, `Localized ME+KL`, `SimNPO+IdK+KL`, and **`CBU`** vs. `Retrain Oracle`, plus a **Monolithic SLM Editing/Unlearning** baseline (no Executive decomposition) on `2-hop Ripple`.
- **D1 (Calibration):** 3-family uncertainty ablation (Answer-Span Entropy/Margin vs. Semantic Entropy $K=5$ vs. Hidden-State Probe) with Split & Mondrian Conformal Risk Control, multi-turn `MiCP`-style risk budgeting, Squeezing Bypass audit, and Post-Mutation Drift analysis.
- **E3 (Language & Cadence):** 100% English repo, benchmark, prompts, and workshop/Findings-track paper draft; tracked in `kanvas.json`.

## 4. Phases & Go/No-Go Gates

| Phase | Target Window | Deliverables | Go/No-Go Gate |
| --- | --- | --- | --- |
| **F0 · Foundation & Bench** | Week 1 | Vault study notes, repo scaffold, Kanvas board, `SynthMeMo-Bench` v1, cached Gemini client, zero-contamination audit | `pytest`/`ruff`/`mypy` green; 0% `Cal`/`Test` leakage; `Zero-Memory Executive` & `Base SLM` `< 5%` EM on `Retain-Test`. |
| **F1 · Protocol & RAG** | Week 2 | Structured multi-turn `ExecutiveLoop`, `Hybrid RAG` (BM25 + `bge-base` + `bge-reranker-v2-m3` + calibrated reranker abstention), MLflow runner | Full $t_0$ and $t_1$ RAG metrics logged in MLflow (accuracy, OOC abstention, tokens, p50/p95 latency). |
| **F2 · MeMo Replica** | Weeks 3–4 | 5-step reflection generator; `Qwen2.5-1.5B` & `3B` LoRA (`Attn+MLP`, $r=32/64$); `1.5B` Full-SFT control; uncertainty hooks in `LocalSLMBackend`; pre-mutation conformal threshold $\hat{\tau}_{t_0}$ | Memory LoRA beats Base SLM by `>= +55 pp`; `>= 75%` 1-hop and `>= 60%` 2-hop EM on `Retain-Test`; LoRA vs. Full-SFT gap documented. |
| **F3 · Mutation Engine** | Weeks 5–7 | Exact $\Delta W$ ops (`Task Negation ΔW`, inherited MeMo Sec. 4.3 `ties_svd`/`dare_ties_svd` merge), `SimNPO+KL`, `Localized ME+KL`, `SimNPO+IdK+KL`, **`CBU`**, `Retrain Oracle`, and **Monolithic SLM** ripple baseline | Best method hits `Old-Fact Leakage < 15%` (incl. paraphrases/inverses), `Update Accuracy >= 75%`, `Retain drop < 5 pp`, Retain PPL drift `< 10%`; Decoupled vs. Monolithic `2-hop Ripple` gap measured. |
| **F4 · Calibration & Drift** | Weeks 8–9 | Uncertainty ablation, Squeezing-Induced Abstention Bypass audit, Split/Mondrian/Multi-turn Conformal Risk Control, Post-Mutation Drift & Recalibration study (testing whether `CBU` preserves $\hat{\tau}_{t_0}$ validity) | `OOC-Test` abstention `>= 80%` (or empirical risk within $\alpha + 0.02$) at `>= 80%` Retain coverage; Squeezing Bypass and `CBU` drift reduction quantified. |
| **F5 · Paper & Demo** | Weeks 10–12 | 3-seed runs + bootstrap 95% CIs, filtered MuSiQue validity check, Pareto efficiency table, CLI demo, 6–8 page IMRaD paper | Reproducible end-to-end from locked configs + MLflow runs; publication-ready tables & figures. |

## 5. State vs. Rationale Rule

- Live task states and dependencies live in `kanvas.json`.
- Architecture rationale and methodological decisions live in `docs/`.
- Disagreement about *state* -> `kanvas.json` wins; disagreement about *why* -> `docs/` wins.
