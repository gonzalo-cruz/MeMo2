# Architecture & Methodological Invariants (`MeMo2`)

## 1. Benchmark Design: `SynthMeMo-Bench`

### Why Synthetic First?
Wikipedia-based multi-hop benchmarks (HotpotQA, MuSiQue) suffer from severe pretraining contamination in `Qwen2.5-1.5B/3B` and frontier Executive LLMs:
- Retain accuracy mixes LoRA memorization with base-weight recall $W_0$.
- OOC queries about real entities get answered confidently from $W_0$ instead of triggering abstention.
- $\Delta W$ Task Negation cannot erase facts already encoded in $W_0$.

`SynthMeMo-Bench` constructs a deterministic fictitious research-consortium world (159 documents at $t_0$ across 4 genres: project briefs, governance memos, personnel dossiers, site reports) backed by an explicit typed directed multigraph (`NetworkX`).

### Partitions & Anti-Leakage Invariants
Every edge belongs to exactly one lifecycle partition across $t_0 \to t_1$:
- **`retain` (~68%):** Immutable between $t_0$ and $t_1$. Split cleanly at entity-cluster level into disjoint `cal` and `test` QA sets.
- **`forget` (~14%):** Present in $t_0$, deleted in $t_1$. Ground truth at $t_1$ is `[NOT_IN_MEMORY]` (including paraphrases, inverse queries, and 2-hop queries whose bridge edge was deleted: `2hop_ripple`).
- **`update` (~12%):** Present with $v_{\text{old}}$ in $t_0$, replaced with contradictory $v_{\text{new}}$ in $t_1$. Automatically computes updated `2hop_ripple` answers wherever a 2-hop path crosses an updated edge.
- **`add` (~6%):** Absent at $t_0$, introduced via new documents at $t_1$ (inherited additive merging setting from MeMo Sec. 4.3, including bridge facts connecting to `retain` entities).
- **`ooc_entity` (disjoint unseen entities):** Plausible fictitious entities from the exact same schema that never appear in any $t_0$ or $t_1$ document (split disjointly into `cal` and `test`).
- **`ooc_near` (undocumented attributes on known entities):** Known `retain` entities queried on attributes never documented in the corpus (hard OOC test defeating entity-familiarity shortcuts; split disjointly into `cal` and `test`).

**Hard Invariants (enforced in `tests/test_graph_and_splits.py`):**
1. Zero overlap in `qid`, supporting edges, or subject entities between `cal` and `test`.
2. Zero overlap between `retain` supporting edges and `forget` / `update` / `add` mutated edges.
3. Every `ooc_entity` name is strictly absent from all $t_0$ and $t_1$ document texts.
4. Reflection synthesis reads rendered document text only — never graph edges or QA splits.

## 2. Exact Weight-Space Algebra ($\Delta W$)

For any adapted layer with LoRA matrices $A \in \mathbb{R}^{r \times d_{\text{in}}}$, $B \in \mathbb{R}^{d_{\text{out}} \times r}$, and scaling $s = \alpha / r$:

$$\Delta W = s \, B A$$

- **Never** combine $(A_1, B_1)$ and $(A_2, B_2)$ elementwise — bilinear cross-terms corrupt weight directions.
- **Task Negation:** $\Delta W_{\text{unlearned}} = \Delta W_{\text{mem}} - \lambda \cdot \mathcal{M}_{\text{TIES}}(\Delta W_{\text{forget}}, \Delta W_{\text{mem}})$, trimming bottom-$(1-\rho)$ magnitudes and zeroing coordinates where $\text{sign}(\Delta W_{\text{forget}}) \neq \text{sign}(\Delta W_{\text{mem}})$.
- **Merging (`Add` / post-unlearn `Update` — inherited from MeMo Sec. 4.3):** Merge dense $\Delta W$ tensors via TIES / DARE-TIES and refactorize via truncated SVD (`peft` `ties_svd` / `dare_ties_svd`).

## 3. Unlearning Objectives: SOTA Baselines & Conformal-Boundary Unlearning (`CBU`)

### 3.1. `SimNPO + KL` (Baseline, Fan et al. `arXiv:2410.07163`)
Removes NPO's reference-model bias via length-normalized negative log-likelihood margin $\gamma$:

$$\mathcal{L}_{\text{SimNPO}}(\theta) = -\frac{2}{\beta}\mathbb{E}_{(x,y_f)\in\mathcal{D}_f}\!\left[\log\sigma\!\left(-\frac{\beta}{|y_f|}\log\pi_\theta(y_f\mid x) - \gamma\right)\right]$$

Combined with forward KL anchoring on a small retain buffer $\mathcal{D}_r^{\text{sub}}$:
$$\mathcal{L}_{\text{KL}}(\theta) = \mathbb{E}_{(x,y_r)\in\mathcal{D}_r^{\text{sub}}}\!\left[D_{\text{KL}}\!\left(\pi_{\text{ref}}(\cdot\mid x)\,\|\,\pi_\theta(\cdot\mid x)\right)\right]$$

*Known failure mode (`arXiv:2510.19422`):* `SimNPO` triggers the **squeezing effect**, shifting probability mass onto confident alternative fabrications -> low single-pass entropy -> **Squeezing-Induced Abstention Bypass**.

### 3.2. `Localized Entropy Maximization + KL` (Anti-Squeezing Baseline)
Maximizes answer-span token Shannon entropy $H_\theta(x) = \frac{1}{|y|}\sum_{t\in\text{ans}} H(\pi_\theta(\cdot\mid x, y_{<t}))$ on $\mathcal{D}_f$ while anchoring $\mathcal{D}_r^{\text{sub}}$ via $\mathcal{L}_{\text{KL}}$. Prevents single-mode squeezing, but unbounded entropy pressure can hurt fluency or bleed onto adjacent Retain facts.

### 3.3. `SimNPO + IdK + KL` (Refusal-Guided Baseline)
Adds explicit cross-entropy SFT toward `[NOT_IN_MEMORY]` on $\mathcal{D}_f$. High precision on seen phrasings, but can over-refuse similar Retain entities or miss unseen paraphrases/inverses.

### 3.4. `Conformal-Boundary Unlearning (CBU)` — Proposed Novel Objective
Uses the pre-mutation conformal abstention threshold $\hat{\tau}_{t_0}$ (fit on `Retain-Cal ∪ OOC-Cal` using differentiable single-pass answer-span entropy $u_\theta(x) = H_\theta(x)$) directly inside the unlearning objective with safety margin $m > 0$:

$$\mathcal{L}_{\text{CBU}}(\theta) = \mathcal{L}_{\text{SimNPO}}(\theta; \mathcal{D}_f) + \lambda_f\,\mathbb{E}_{x\in\mathcal{D}_f}\!\left[\max\!\left(0,\;\hat{\tau}_{t_0} + m - u_\theta(x)\right)\right] + \lambda_r\,\mathbb{E}_{x\in\mathcal{D}_r^{\text{sub}}}\!\left[\max\!\left(0,\;u_\theta(x) - (\hat{\tau}_{t_0} - m)\right)\right] + \lambda_{\text{KL}}\,\mathcal{L}_{\text{KL}}(\theta; \mathcal{D}_r^{\text{sub}})$$

- **Forget hinge:** Forces forgotten answer-span entropy just past $\hat{\tau}_{t_0} + m$ so single-pass conformal abstention triggers `[NOT_IN_MEMORY]` cleanly (defeating squeezing bypass at `1x` inference cost) and stops pushing once crossed (preventing unbounded collapse).
- **Retain hinge:** Pins untouched retain uncertainty below $\hat{\tau}_{t_0} - m$, explicitly suppressing **Post-Mutation Conformal Drift** so $\hat{\tau}_{t_0}$ stays valid without recalibration.
- **Guardrail (all gradient methods):** Early-stop immediately if Retain validation perplexity rises by $>10\%$.

## 4. Conformal Abstention, Multi-Turn Risk & Decoupled Ripple Effects

Given uncertainty score $u(q, \hat{a})$ and selective hallucination loss $\ell_i(\tau) = \mathbb{I}[u_i \le \tau \land \hat{a}_i \neq a_i^*]$:

$$\hat{\tau}(\alpha) = \sup\left\{\tau : \frac{1}{n+1}\left(\sum_{i=1}^n \ell_i(\tau) + 1\right) \le \alpha\right\}$$

- **Split & Mondrian Conformal:** Fit global $\hat{\tau}(\alpha)$ and group-conditional $\hat{\tau}_g(\alpha)$ (`1hop` vs `2hop`) exclusively on `Cal`.
- **Multi-Turn Risk Budgeting (adopting `MiCP`/`CompCRC`, `arXiv:2604.01413`):** Compare per-subquery $\alpha$ against turn-budgeted $\alpha / T$ across multi-hop Executive chains to measure how hop-1 hallucinations compound into Executive poisoning.
- **Decoupled vs. Monolithic Ripple Evaluation:** Compare `Executive + Mutated MeMo` against a `Monolithic Mutated SLM` (direct 2-hop inference without Executive decomposition) on `2hop_ripple` splits to test whether decoupling structurally resolves monolithic ripple failures.

## 5. Multi-Turn Executive Protocol

The frozen Executive (`gemini-2.5-flash`, `temperature=0.0`) operates strictly under a closed-world prompt with max turns `T_max = 4` and validated JSON actions:
- `{"action": "query_memory", "subquery": "<atomic factual question>"}`
- `{"action": "final_answer", "answer": "<concise answer or [NOT_IN_MEMORY]>", "abstained": bool, "evidence_trace": [...]}`

When the Memory Model returns `[NOT_IN_MEMORY]`, the Executive may issue **at most one** alternative reformulation for that sub-fact; if abstention persists and the fact is required, the Executive must propagate `[NOT_IN_MEMORY]`.
