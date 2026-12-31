# `eeg-leakguard` API & Mathematical Specification

- **Schema Version**: `1.0.0`
- **Package Version**: `0.2.1`
- **Core Runtime Dependencies**: `numpy>=1.23`, `scipy>=1.10`, Python `>=3.10` standard library only
- **Optional Extras (strictly lazy-imported)**: `scikit-learn`, `mne`, `torch`

---

## 1. Mathematical Definitions

### 1.1 Split Integrity (`eeg_leakguard.splits`)

Let $N$ be the number of samples, with split assignment $p_i \in \mathcal{P}$ (or $K$ CV folds $\{(I_k^{\text{train}}, I_k^{\text{val}})\}_{k=0}^{K-1}$).

1. **Direct Index Leakage (CV folds)**: For every fold $k$, $I_k^{\text{train}} \cap I_k^{\text{val}} \ne \emptyset$ is a `leakage` `ERROR` (`CV_INDEX_OVERLAP`). Out-of-bounds indices outside $[0, N)$ raise `ValueError`.
2. **Hierarchical Entity Scoping (BIDS-Safe)**:
   - Subject entity key: $e_i^{\text{subj}} = \operatorname{str}(s_i)$.
   - Session entity key: if `subjects` is provided, $e_i^{\text{ses}} = (\operatorname{str}(s_i), \operatorname{str}(\text{ses}_i))$; otherwise $\operatorname{str}(\text{ses}_i)$. Scoping prevents false collisions when distinct subjects share generic labels such as `"ses-01"`.
   - Block/recording entity key: scoped by all provided parent identifiers among `(subject, session, block)`.
   - For every unordered distinct split pair $\{a, b\} \subset \mathcal{P}$ (or `(train, val)` within fold $k$), entity overlap is $O(a, b) = \{e_i : p_i = a\} \cap \{e_j : p_j = b\}$. Non-empty overlap emits a `leakage` `ERROR` when the corresponding `require_*_disjoint=True` (default), or `WARNING` if explicitly relaxed (e.g., `require_subject_disjoint=False` for intentional within-subject protocols).
3. **Temporal-Gap Leakage**:
   - Within each temporal group $g$ (explicit `temporal_group_keys`, or composite `(subject, session, block)`, or a single global group if none given), for cross-split samples $(i, j)$ with $g_i = g_j$ and $p_i \ne p_j$:
     $$\operatorname{gap}(i, j) = |t_i - t_j|$$
   - A temporal-gap violation occurs iff $\operatorname{gap}(i, j) < \Delta_{\min}$ (`min_temporal_gap > 0`) beyond the floating-point rounding tolerance $\varepsilon = \max(10^{-12} \Delta_{\min},\, 4 \cdot \operatorname{ulp}(\max(\Delta_{\min}, |t_i|, |t_j|)))$ applied **only when** $\operatorname{gap}(i, j) > 0.0$ (so exact ties $\operatorname{gap} = 0.0$ remain flagged even for subnormal thresholds, and Unix-epoch timestamps near $1.7 \times 10^9\text{ s}$ retain sub-microsecond precision rather than millisecond slack). Sorting timestamps within each group yields exact detection in $O(N \log N + V)$ time (where $V$ is the number of violating pairs) and exact global $\min_{g_i = g_j,\, p_i \ne p_j} |t_i - t_j|$.
   - **Causal Split Order (optional)**: When `require_causal_order=True`, enforces chronological ordering across `causal_split_order` (default `("train", "val", "test")`) within each temporal group using the same relative gap tolerance helper (`SPLIT_CAUSAL_ORDER_VIOLATION`).
4. **Class-Structure Diagnostics**:
   - For each split (or train/val partition per fold), let $C_s$ be the number of distinct classes present in `labels`.
   - If $C_s < 2$: record split in `single_class_splits` and emit a `quality` `WARNING` (`SPLIT_SINGLE_CLASS`).
   - If $C_s \ge 2$: compute $R_s = \frac{\max_c n_{s,c}}{\min_c n_{s,c}}$. If $R_s > \text{imbalance\_ratio\_threshold}$ (default `10.0`), record in `class_imbalance_warnings` and emit a `quality` `WARNING`.

---

### 1.2 Window Overlap & Near-Duplicates (`eeg_leakguard.overlap`)

Let window $i \in \{0, \dots, N-1\}$ have half-open/closed interval $[s_i, e_i]$ with $s_i < e_i$, split $p_i$, recording group $g_i$, and optional flattened signal/feature vector $v_i \in \mathbb{R}^D$.

1. **Interval Overlap & Guard-Band Inequality**:
   For any cross-split window pair $(i, j)$ in the same recording group ($g_i = g_j$, $p_i \ne p_j$), define the **signed inter-window gap**:
   $$d(i, j) = \max(s_i, s_j) - \min(e_i, e_j)$$
   - **Interval Overlap** (`leakage` `ERROR`): occurs iff
     $$d(i, j) < 0 \iff \min(e_i, e_j) > \max(s_i, s_j)$$
     with positive overlap duration $L_{\text{ov}}(i, j) = -d(i, j) > 0$ and temporal intersection-over-union:
     $$\operatorname{IoU}(i, j) = \frac{L_{\text{ov}}(i, j)}{\max(e_i, e_j) - \min(s_i, s_j)} \in (0, 1]$$
   - **Guard-Band Violation** (`leakage` `ERROR`, when $\Delta_{\text{guard}} > 0$): occurs for non-overlapping cross-split pairs satisfying
     $$0 \le d(i, j) < \Delta_{\text{guard}}$$
     Separating $d < 0$ (overlap) from $0 \le d < \Delta_{\text{guard}}$ (guard-band violation) prevents double-counting; total proximity violations equal `cross_split_interval_overlaps + guard_band_violations`. Boundary-touching windows ($d = 0$) are non-overlapping when $\Delta_{\text{guard}} = 0$, and violate any positive guard band $\Delta_{\text{guard}} > 0$.
   - Computed per group via sweep-line sorted by $s_i$ with per-split max-heaps in $O(N \log N + V \log N)$ time, using the same ULP-based rounding tolerance $\varepsilon = \max(10^{-12}\Delta_{\text{guard}},\, 4 \cdot \operatorname{ulp}(\max(\Delta_{\text{guard}}, |t_a|, |t_b|)))$ only when the gap is strictly positive.

2. **Exact Content-Hash Duplicates**:
   - Flatten window $x_i$ to a C-contiguous little-endian `float64` vector, canonicalize `-0.0` to `+0.0`, optionally round to `hash_quantization_decimals`, and compute its SHA-256 digest.
   - Any cross-split pair $(i, j)$ with $p_i \ne p_j$ and identical digest is counted in `exact_duplicate_pairs` (`leakage` `ERROR`). If `hash_quantization_decimals` collapses $\ge 50\%$ of non-zero windows to exact zero (e.g., Volt-scale EEG $\sim 10^{-6}\text{ V}$), emits `OVERLAP_QUANTIZATION_COLLAPSE` (`WARNING`).

3. **Cosine & Pearson Near-Duplicates**:
   - **Cosine similarity**:
     $$\operatorname{sim}_{\cos}(v_i, v_j) = \frac{v_i^\top v_j}{\|v_i\|_2 \|v_j\|_2} \in [-1, 1]$$
   - **Pearson correlation**: let $\tilde{v}_i = v_i - \bar{v}_i \mathbf{1}_D$ where $\bar{v}_i = \frac{1}{D}\sum_{d=1}^D v_{i,d}$. Then
     $$\operatorname{sim}_{\text{Pearson}}(v_i, v_j) = \frac{\tilde{v}_i^\top \tilde{v}_j}{\|\tilde{v}_i\|_2 \|\tilde{v}_j\|_2} \in [-1, 1]$$
   - A cross-split pair $(i, j)$ with $p_i \ne p_j$ is counted in `near_duplicate_pairs` (`leakage` `ERROR`) iff $\operatorname{sim}(v_i, v_j) \ge \tau$ (default $\tau = 0.99$) and it was not already counted as an exact-hash duplicate when `check_exact_hash=True`. `max_cross_split_similarity` reports the true maximum similarity across all evaluated cross-split pairs.
   - Pairwise similarities are evaluated in bounded-memory blocks of size `block_size` in $O(N^2 D)$ time. Zero-norm (cosine) or zero-variance (Pearson) windows emit a `WARNING` (`OVERLAP_ZERO_NORM_WINDOWS` / `OVERLAP_ZERO_VARIANCE_WINDOWS`) and are excluded from near-duplicate pairing (identical zero windows are still detected by exact hashing).

4. **Guard-Band Sensitivity Curve (`audit_guard_band_curve`)**:
   - For each $\Delta \in \text{guard\_bands}$, mark every `eval_split` window $i$ as *contaminated* iff $\exists j$ with $g_j = g_i$, $p_j \ne p_i$, and $d(i, j) < \Delta$.
   - Reports violating pair count, affected/surviving `eval_split` counts and fraction, and optional surviving-window classification accuracy when `y_true` and `y_pred` are provided.

---

### 1.3 Subject-Aware Calibration (`eeg_leakguard.calibration`)

Given true labels $y_i \in \{0, \dots, C-1\}$ and predicted probability rows $p_i \in \Delta^{C-1}$ (for binary 1D inputs $q_i \in [0, 1]$, promoted to $[1 - q_i, q_i]$), define predicted confidence $\hat{c}_i = \max_c p_{i,c}$, predicted label $\hat{y}_i = \arg\max_c p_{i,c}$, and correctness indicator $a_i = \mathbb{1}[\hat{y}_i = y_i]$.

1. **Confidence Binning**:
   - `uniform`: $M$ equal-width bins partitioning $[0, 1]$: $B_1 = [0, 1/M]$ (left-closed to retain $\hat{c}_i = 0$) and $B_m = ((m-1)/M, m/M]$ for $m = 2, \dots, M$.
   - `quantile`: empirical quantile edges at $\{0, 1/M, \dots, 1\}$ over $\{\hat{c}_i\}$, collapsing tied edges cleanly.
2. **Pooled ECE**:
   $$\operatorname{ECE}_{\text{pooled}} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left| \operatorname{acc}(B_m) - \operatorname{conf}(B_m) \right| \in [0, 1]$$
   where $\operatorname{acc}(B_m) = \frac{1}{|B_m|} \sum_{i \in B_m} a_i$ and $\operatorname{conf}(B_m) = \frac{1}{|B_m|} \sum_{i \in B_m} \hat{c}_i$ (empty bins contribute $0$).
3. **Subject-Macro ECE & Divergence Flag**:
   Let $\mathcal{S}_{\text{valid}} = \{s : n_s \ge n_{\min}\}$ be subjects meeting `min_samples_per_subject`. Computing $\operatorname{ECE}_s$ on each subject $s$'s samples independently:
   $$\operatorname{ECE}_{\text{macro}} = \frac{1}{|\mathcal{S}_{\text{valid}}|} \sum_{s \in \mathcal{S}_{\text{valid}}} \operatorname{ECE}_s, \qquad \sigma_{\text{subj}} = \sqrt{\frac{1}{|\mathcal{S}_{\text{valid}}|} \sum_{s \in \mathcal{S}_{\text{valid}}} \left(\operatorname{ECE}_s - \operatorname{ECE}_{\text{macro}}\right)^2}$$
   (Population standard deviation, `ddof=0`, so $|\mathcal{S}_{\text{valid}}| = 1 \implies \sigma_{\text{subj}} = 0.0$.)
   $$\text{pooled\_vs\_macro\_gap} = \left| \operatorname{ECE}_{\text{macro}} - \operatorname{ECE}_{\text{pooled}} \right| \ge 0$$
   When `pooled_vs_macro_gap > max_pooled_macro_gap` (default `0.05`) and fewer than `50%` of evaluated subjects are single-class, emit `CALIBRATION_POOLED_MACRO_DIVERGENCE` (`WARNING`, or `ERROR` when `fail_on_pooled_macro_gap=True`) to flag dominant-subject masking under unequal epoch counts.
   - When `>= 50%` of evaluated subjects contain only one ground-truth class, `CALIBRATION_SINGLE_CLASS_SUBJECT` is escalated to `WARNING` and `CALIBRATION_POOLED_MACRO_DIVERGENCE` is suppressed (on single-label subjects, $\mathbb{E}[\operatorname{ECE}_s(c)] = \text{acc} + c(1 - 2\cdot\text{acc}) > 0$ even under perfect calibration). `subject_level_summary` is populated automatically (and `compute_subject_level_calibration(logits, y_true, subjects)` can be called directly) with subject-aggregated accuracy, balanced accuracy, Brier, NLL, and Cox logistic recalibration intercept/slope.
   - Per-subject and macro proper scoring rules (`subject_macro_brier`, `subject_macro_nll`) are reported alongside `CALIBRATION_SMALL_SAMPLE_BIAS` whenever any evaluated subject has fewer than `3 * n_bins` samples, and `CALIBRATION_SMALL_POOLED_SAMPLE_BIAS` (`INFO`) when `n_samples < max(100, 10 * n_bins)`.
   - `TemperatureScalingResult` also reports optional `test_subject_macro_nll_before/after` and `test_subject_macro_brier_before/after`.
   - Optional `val_subjects` verifies zero subject overlap between validation (temperature scaling fit) and held-out test sets (`CALIBRATION_VAL_TEST_SUBJECT_LEAKAGE`, `leakage` `ERROR`). Passing `val_subjects` without `val_logits` raises `ValueError`.
   - When both `probs` and `logits` are supplied and $\max |p - \operatorname{softmax}(z)| > 10^{-2}$, emits `CALIBRATION_PROBS_LOGITS_MISMATCH` (`WARNING`); when consistent, NLL uses exact `log_softmax` so `res.nll` matches `temperature_scaling.test_nll_before`.
4. **Proper Scoring Rules**:
   - **Multi-class Brier score** (Brier, 1950):
     $$\operatorname{Brier} = \frac{1}{N} \sum_{i=1}^{N} \sum_{c=0}^{C-1} \left(p_{i,c} - \mathbb{1}[y_i = c]\right)^2 \in [0, 2]$$
     *(Note: for binary $C=2$ with $p_i = [1 - q_i, q_i]$, this equals $2 \cdot \frac{1}{N}\sum_i (q_i - y_i)^2$, maintaining formula continuity across binary and multi-class tasks.)*
   - **Mean Negative Log-Likelihood (NLL)**:
     $$\operatorname{NLL} = -\frac{1}{N} \sum_{i=1}^{N} \log \operatorname{clip}\!\left(p_{i, y_i},\, 10^{-15},\, 1.0\right)$$
5. **Validation-Only Temperature Scaling (`fit_split = "val"`)**:
   - Strictly on $(Z_{\text{val}}, y_{\text{val}})$, minimize cross-entropy (convex in inverse temperature $1/T$, unimodal in $\theta = \log T$) with $T \in [T_{\min}, T_{\max}]$:
     $$T^* = \arg\min_{T \in [T_{\min}, T_{\max}]} -\frac{1}{N_{\text{val}}} \sum_{i=1}^{N_{\text{val}}} \log \operatorname{softmax}(z_i / T)_{y_i}$$
   - If numerical optimization yields $\operatorname{NLL}_{\text{val}}(T^*) > \operatorname{NLL}_{\text{val}}(1.0)$, fall back to $T^* = 1.0$, guaranteeing $\operatorname{NLL}_{\text{val}}^{\text{after}} \le \operatorname{NLL}_{\text{val}}^{\text{before}}$.
   - Freeze $T^*$ and evaluate on held-out `logits` (test) without refitting.

---

### 1.4 Out-of-Distribution Detection (`eeg_leakguard.ood`)

#### Strict Conventions (Recorded in Every `OODAuditResult`)
- **`score_direction = "higher_is_ood"`**: Higher scalar score $\implies$ more likely OOD; lower score $\implies$ more likely ID.
- **`fpr95_definition = "fpr_ood_at_95_tpr_id"`**: Acceptance rule is "classify $x$ as ID iff $s(x) \le \tau$." Choose $\tau_{95}$ attaining $\ge 95\%$ ID acceptance rate ($\operatorname{TPR}_{\text{ID}}$) and report the fraction of OOD samples falsely accepted as ID ($\operatorname{FPR}_{\text{OOD}}$). Lower is better (`0.0` is ideal).
- **`fit_split = "train"`**: Every detector fits parameters strictly on `X_train` (and optional `y_train`), never inspecting `X_id_test` or `X_ood_test`.

#### Scorers
1. **MSP (`MSPScorer`)**:
   $$s_{\text{MSP}}(x) = 1 - \max_{c} \operatorname{softmax}(z / T)_c \in [0, 1]$$
   (Or $1 - \max_c p_c$ when `input_type="probs"`.)
2. **Regularized Mahalanobis (`MahalanobisScorer`)**:
   Given ID training embeddings $X_{\text{train}} \in \mathbb{R}^{n \times p}$:
   - Compute per-class means $\hat{\mu}_c$ (when `class_conditional=True` and `y_train` is supplied) or pooled mean $\hat{\mu}$, centered residuals $R_i = x_i - \hat{\mu}_{y_i}$, and MLE sample covariance $S = \frac{1}{n} R^\top R \in \mathbb{R}^{p \times p}$.
   - **Analytical Ledoit-Wolf shrinkage** (`covariance_method="ledoit_wolf"`):
     Shrink $S$ toward the scaled identity target $F = \mu_{\text{tr}} I_p$, where $\mu_{\text{tr}} = \operatorname{tr}(S) / p$:
     $$\hat{\beta}^2 = \frac{1}{n^2} \sum_{i=1}^{n} \|R_i R_i^\top - S\|_F^2 = \frac{1}{n^2} \sum_{i=1}^{n} \left( \|R_i\|_2^4 - 2 R_i^\top S R_i + \|S\|_F^2 \right)$$
     $$\hat{\delta}^2 = \|S - \mu_{\text{tr}} I_p\|_F^2 = \|S\|_F^2 - p \mu_{\text{tr}}^2$$
     $$\hat{\alpha} = \begin{cases} 1.0 & \text{if } \hat{\delta}^2 \le 10^{-15} \\ \operatorname{clip}\!\left(\frac{\min(\hat{\beta}^2, \hat{\delta}^2)}{\hat{\delta}^2},\, 0,\, 1\right) & \text{otherwise} \end{cases}$$
     $$\hat{\Sigma}_{\text{LW}} = (1 - \hat{\alpha}) S + \hat{\alpha} \mu_{\text{tr}} I_p$$
     Safe for $p > n$ and singular $S$. If $\mu_{\text{tr}} \le 10^{-12}$ (all features zero-variance) or $\hat{\Sigma}_{\text{LW}}$ is numerically non-SPD, add diagonal jitter `ridge_eps * I_p` and emit a `WARNING`.
   - **Ridge covariance** (`covariance_method="ridge"`): $\hat{\Sigma}_{\text{ridge}} = S + \epsilon I_p$ with $\epsilon = \text{ridge\_eps} > 0$.
   - Precision quadratic forms are solved via Cholesky factorization (`scipy.linalg.cho_factor` / `cho_solve`) with symmetric eigendecomposition fallback (`np.linalg.eigh` with eigenvalue floor `ridge_eps`).
   - Optional `standardize=True` applies train-only per-feature z-score standardization before covariance estimation. When `standardize=False` and `p >= 2` with `max_feature_std / min_nonzero_feature_std > 1e3`, emits `OOD_FEATURE_SCALE_DISPARITY` (`WARNING`).
   - At extreme scales ($\ge 10^{150}$) where `scale**2` overflows `float64`, `covariance_` is stored as `None` with `OOD_MAHALANOBIS_COV_OVERFLOW` (`WARNING`) while `score()` remains exact via scaled Cholesky/`eigh` solves.
   - Both `mahalanobis` and `knn` perform a bounded 1-NN Euclidean train-test exact-match check (`n_train * n_id_test <= 2_000_000`, emitting `OOD_EXACT_MATCH_SKIPPED` at `INFO` when exceeded), scaling tolerance by peak-to-peak feature variation rather than `max|X|` (immune to large DC offsets) and emitting `OOD_TRAIN_TEST_EXACT_MATCH` (`WARNING`) when $\ge 50\%$ of ID test rows match `X_train`.
   - `covariance_method="ridge"` scales residuals prior to $R^\top R$ both for tiny scales (`mu_tr < 1e-8`) and large magnitudes (`max|R| > 1e8`), preventing overflow around $10^{155}$.
   - Optional `id_train_groups` on `audit_ood` emits `OOD_PSEUDOREPLICATION_LOW_EFFECTIVE_N` (`WARNING`) when `n_unique_groups < feature_dim < n_train`.
   - Score:
     $$s_{\text{Maha}}(x) = \min_{c} \sqrt{\max\!\left(0,\, (x - \hat{\mu}_c)^\top \hat{\Sigma}^{-1} (x - \hat{\mu}_c)\right)} \ge 0$$
3. **kNN Distance (`KNNScorer`)**:
   - Optionally L2-normalize rows ($z_i = x_i / \|x_i\|_2$, enforced for `metric="cosine"`; zero-norm rows kept at zero with a `WARNING`).
   - Distance $d(z, z_j)$ is Euclidean $\|z - z_j\|_2$ (`metric="l2"`) or cosine distance $1 - z^\top z_j \in [0, 2]$ (`metric="cosine"`).
   - Score: $s_{\text{kNN}}(x) = d_{(k_{\text{eff}})}(x, Z_{\text{train}})$, the $k_{\text{eff}}$-th smallest distance to the training reference bank, where $k_{\text{eff}} = \min(k, n_{\text{train}})$.

#### Exact Evaluation Metrics (`compute_ood_metrics`)
Let $S_{\text{ID}} = \{s_i^{\text{ID}}\}_{i=1}^{n_{\text{ID}}}$ and $S_{\text{OOD}} = \{s_j^{\text{OOD}}\}_{j=1}^{n_{\text{OOD}}}$ under `higher_is_ood`:

- **AUROC (exact Mann-Whitney U with midrank tie handling, OOD positive)**:
  $$\operatorname{AUROC} = \frac{1}{n_{\text{ID}} n_{\text{OOD}}} \sum_{i=1}^{n_{\text{ID}}} \sum_{j=1}^{n_{\text{OOD}}} \left(\mathbb{1}[s_j^{\text{OOD}} > s_i^{\text{ID}}] + \frac{1}{2}\mathbb{1}[s_j^{\text{OOD}} = s_i^{\text{ID}}]\right)$$
  Computed in $O((n_{\text{ID}} + n_{\text{OOD}})\log(n_{\text{ID}} + n_{\text{OOD}}))$ via `scipy.stats.rankdata(..., method="average")`.
- **AUPRC (exact step-function Average Precision, OOD positive)**:
  Over unique thresholds $t_1 > t_2 > \dots > t_U$ with $\operatorname{TP}_u = \sum \mathbb{1}[s^{\text{OOD}} \ge t_u]$, $\operatorname{FP}_u = \sum \mathbb{1}[s^{\text{ID}} \ge t_u]$, $\operatorname{Rec}_u = \operatorname{TP}_u / n_{\text{OOD}}$, $\operatorname{Prec}_u = \operatorname{TP}_u / (\operatorname{TP}_u + \operatorname{FP}_u)$:
  $$\operatorname{AUPRC} = \sum_{u=1}^{U} \left(\operatorname{Rec}_u - \operatorname{Rec}_{u-1}\right) \operatorname{Prec}_u, \quad \operatorname{Rec}_0 = 0$$
- **FPR@95TPR (`fpr_ood_at_95_tpr_id`)**:
  Let $s_{(1)}^{\text{ID}} \le \dots \le s_{(n_{\text{ID}})}^{\text{ID}}$ be sorted ID test scores and $k_{95} = \lceil \text{tpr\_level} \cdot n_{\text{ID}} \rceil$ (1-indexed, default `tpr_level=0.95`). Define $\tau_{95} = s_{(k_{95})}^{\text{ID}}$. Then:
  $$\operatorname{FPR@95TPR} = \frac{1}{n_{\text{OOD}}} \sum_{j=1}^{n_{\text{OOD}}} \mathbb{1}\left[s_j^{\text{OOD}} \le \tau_{95}\right]$$
  **Tie-handling invariant**: Uses non-strict $\le \tau_{95}$ for both ID acceptance and OOD false-acceptance, guaranteeing $\operatorname{TPR}_{\text{ID}}(\tau_{95}) \ge 0.95$ and conservative behavior on constant/tied scores (identical ID and OOD scores yield $\operatorname{AUROC} = 0.5$ and $\operatorname{FPR@95TPR} = 1.0$, never an optimistic `0.0`).

---

## 2. Public Python API Signatures

| Module | Symbol | Key Inputs (Shape / Dtype) | Output |
| --- | --- | --- | --- |
| `schema` | `AuditReport` | `splits`, `overlap`, `calibration`, `ood`, `input_fingerprints`, `config`, `findings` | Versioned dataclass with `finalize()`, `resolve_exit_code()`, `to_dict()`, `to_json()`, `from_dict()`, `from_json()` |
| `schema` | `fingerprint_array` | `arr: ArrayLike` (any shape/dtype), `name: str` | `InputFingerprint` (deterministic SHA-256) |
| `schema` | `fingerprint_mapping` | `mapping: Mapping[str, Any]`, `name: str` | `InputFingerprint` |
| `schema` | `fingerprint_file` | `path: str \| Path`, `name: str \| None` | `InputFingerprint` (records basename only) |
| `schema` | `get_audit_report_json_schema` | *(none)* | `dict[str, Any]` (JSON Schema) |
| `splits` | `audit_splits` | `splits (N,)`; opt `subjects`, `sessions`, `blocks`, `timestamps (N,) float`, `labels (N,)`, `min_temporal_gap`, `temporal_group_keys`, `require_causal_order`, `causal_split_order` | `SplitAuditResult` |
| `splits` | `audit_cv_splits` | `folds: Sequence[(train_idx, val_idx)]`; opt `n_samples`, `subjects`, `sessions`, `blocks`, `timestamps`, `labels` | `SplitAuditResult` (`n_folds` & `per_fold_summary` populated) |
| `overlap` | `audit_window_overlap` | `starts (N,) float`, `ends (N,) float`, `splits (N,)`; opt `groups (N,)`, `guard_band >= 0` | `OverlapAuditResult` |
| `overlap` | `audit_near_duplicates` | `windows (N, ...) float`, `splits (N,)`; `metric`, `threshold`, `check_exact_hash`, `block_size` | `OverlapAuditResult` |
| `overlap` | `audit_overlap` | `splits (N,)`; opt `(starts, ends, groups, guard_band)` and/or `windows` | `OverlapAuditResult` |
| `overlap` | `audit_guard_band_curve` | `starts (N,)`, `ends (N,)`, `splits (N,)`, `guard_bands`; opt `groups`, `eval_split`, `y_true`, `y_pred` | `list[dict[str, Any]]` |
| `calibration` | `compute_ece` | `y_true (N,) int`, `probs (N, C) \| (N,) float`; `n_bins`, `strategy` | `tuple[float, list[dict[str, Any]]]` |
| `calibration` | `compute_subject_ece` | `y_true (N,) int`, `probs (N, C) \| (N,) float`, `subjects (N,)` | `dict[str, Any]` (macro ECE, std, min, max, per-subject dict) |
| `calibration` | `compute_subject_level_calibration` | `logits (N, C) \| (N,)`, `y_true (N,)`, `subjects (N,)`; opt `temperature=1.0` | `dict[str, Any]` (subject accuracy, balanced accuracy, Brier, NLL, Cox intercept/slope) |
| `calibration` | `TemperatureScaler` | `.fit(logits_val (N_v, C), y_val (N_v,))`, `.transform(logits (N, C))` | Calibrated `np.ndarray (N, C) float64` |
| `calibration` | `audit_calibration` | `y_true (N,)`, `probs` or `logits`; opt `subjects`, `val_logits`, `val_y_true`, `val_subjects`, `max_ece`, `max_pooled_macro_gap` | `CalibrationAuditResult` |
| `ood` | `compute_ood_metrics` | `id_scores (N_id,) float`, `ood_scores (N_ood,) float`; `tpr_level=0.95` | `dict[str, Any]` (`auroc`, `auprc`, `fpr_at_95_tpr`, `threshold_at_95_tpr`, stats) |
| `ood` | `MSPScorer` | `.fit(X_train?, y_train?)`, `.score(X (N, C))` | `np.ndarray (N,) float64` (`higher_is_ood`) |
| `ood` | `MahalanobisScorer` | `.fit(X_train (N_tr, p), y_train?)`, `.score(X (N, p))`; `standardize=False` | `np.ndarray (N,) float64` (`higher_is_ood`) |
| `ood` | `KNNScorer` | `.fit(X_train (N_tr, p), y_train?)`, `.score(X (N, p))` | `np.ndarray (N,) float64` (`higher_is_ood`) |
| `ood` | `audit_ood` | `method`, `X_id_test`, `X_ood_test`, opt `X_train`, `y_train`, `id_train_groups`, `standardize=False`, thresholds `min_auroc`, `max_fpr95` | `OODAuditResult` |
| `adapters` | `from_sklearn_cv` | `splitter`, `X`, opt `y`, `groups` | `list[tuple[np.ndarray, np.ndarray]]` (`int64`) |
| `adapters` | `from_mne_epochs` | `epochs: mne.BaseEpochs`; opt column names, `extract_data` | `dict[str, Any]` (`starts`, `ends`, `timestamps`, `labels`, metadata) |
| `adapters` | `from_torch_logits` | `logits: torch.Tensor \| ArrayLike`, opt `y_true` | `np.ndarray float64` or `(logits_np, y_np)` |

---

## 3. CLI Specification, File Formats & Exit Codes

### 3.1 Subcommands & Input File Conventions

| Subcommand | Required / Primary Inputs | Supported Formats & Expected Keys/Columns |
| --- | --- | --- |
| `eeg-leakguard audit-splits` | `--input` | **CSV / TSV / JSON (list of records or column dict) / NPZ**: required `split`; optional `subject`, `session`, `block`, `timestamp`, `label`, and `--temporal-group-col` (plus `--require-causal-order` and config `causal_split_order` / `temporal_group_keys`). |
| `eeg-leakguard audit-overlap` | `--metadata` and/or `--windows` | **Metadata CSV/TSV/JSON/NPZ**: `split`, `start`, `end`, opt `group`. **Windows NPZ**: `windows` `(N, ...)`, plus `splits` (if `--metadata` omitted). |
| `eeg-leakguard audit-calibration` | `--input`, opt `--val-input`, `--val-subjects` | **NPZ** (recommended): `y_true`, and `probs` and/or `logits`, opt `subjects`; `--val-input` (**NPZ / CSV / TSV / JSON**) requires `logits`, `y_true`, and optional `subjects`; optional `--val-subjects` overrides validation subject IDs from a separate CSV/TSV/JSON/NPZ file. **CSV/TSV/JSON**: `y_true`, opt `subject`, plus `prob_0..prob_{C-1}` or `logit_0..logit_{C-1}` (or `prob`/`logit` for binary). |
| `eeg-leakguard audit-ood` | `--input`, opt `--standardize` | **NPZ**: required `X_id_test`, `X_ood_test`; `X_train` (required for `mahalanobis`/`knn`), opt `y_train`, opt `id_train_groups`. |
| `eeg-leakguard audit-all` | `--config` or per-module flags | **JSON config** with optional sections `"splits"`, `"overlap"`, `"calibration"`, `"ood"`, plus `--strict`, `--format`, `--summary`, and `--out`. |

All subcommands support `--strict` (promotes warnings to failures using the category precedence below), `--format {json,text,markdown}`, `--summary` (prints human-readable summary to stdout even when `--out` is set), and `--out <path>` (always writes UTF-8 strict JSON without `NaN`/`Infinity`; writes to stdout when omitted). Top-level `--version` prints `eeg-leakguard 0.2.1`.

### 3.2 Exit Code Precedence Table

| Precedence | Code | Enum Name | Trigger Condition (`strict=False`) | Additional Trigger (`--strict`) |
| --- | --- | --- | --- | --- |
| 1 (highest) | `4` | `INPUT_VALIDATION_ERROR` | Missing/malformed inputs, shape/dtype errors, or `validation` `ERROR` finding | `validation` `WARNING` finding |
| 2 | `2` | `LEAKAGE_DETECTED` | `splits` or `overlap` status is `fail`, or any `leakage` `ERROR` finding | `splits` or `overlap` status is `warn`, or any `leakage` `WARNING` finding |
| 3 | `3` | `QUALITY_THRESHOLD_FAILED` | `calibration` or `ood` status is `fail`, or any `quality` `ERROR` finding | `calibration` or `ood` status is `warn`, or any remaining `WARNING` finding |
| 4 | `1` | `RUNTIME_ERROR` | Unhandled exception or `runtime` `ERROR` finding | *(same)* |
| 5 (lowest) | `0` | `OK` | All executed checks clean (no errors; warnings permitted) | Zero errors and zero warnings |

### 3.3 Example `audit_report.json`

```json
{
  "schema_version": "1.0.0",
  "package_version": "0.2.1",
  "timestamp_utc": "2026-01-15T12:00:00Z",
  "input_fingerprints": [
    {
      "name": "splits_metadata",
      "kind": "file",
      "sha256": "<64-hex-sha256-digest-of-metadata.csv>",
      "shape": null,
      "dtype": null,
      "n_bytes": 4096,
      "metadata": {"filename": "metadata.csv"}
    }
  ],
  "config": {"strict": false, "min_temporal_gap": 5.0},
  "status": "fail",
  "exit_code": 2,
  "findings": [],
  "splits": {
    "status": "fail",
    "n_samples": 1200,
    "split_counts": {"train": 800, "val": 200, "test": 200},
    "n_folds": null,
    "subject_overlaps": {"train__test": ["sub-04"]},
    "session_overlaps": {},
    "block_overlaps": {},
    "temporal_gap_violations": [],
    "min_temporal_gap_observed": 12.5,
    "per_fold_summary": [],
    "single_class_splits": [],
    "class_imbalance_warnings": [],
    "findings": [
      {
        "code": "SPLIT_SUBJECT_LEAKAGE",
        "module": "splits",
        "severity": "error",
        "category": "leakage",
        "message": "Subject(s) ['sub-04'] appear in both 'train' and 'test'.",
        "details": {"pair": "train__test", "subjects": ["sub-04"]}
      }
    ],
    "summary": {"leakage_detected": true, "total_subject_overlap_pairs": 1}
  },
  "overlap": null,
  "calibration": null,
  "ood": null
}
```

---

## 4. Edge-Case Policy Matrix

| Edge Case | Modules Affected | Required Behavior |
| --- | --- | --- |
| **`NaN` or `Inf` in numeric inputs** (`timestamps`, `starts`/`ends`, `windows`, `probs`/`logits`, `X_*`) | All | Reject with `ValueError` (CLI exit code `4`). Never silently drop rows or propagate `NaN` into metrics. |
| **Non-finite derived metrics** (e.g., undefined ratio) | `schema` + all | Represented in Python as `None` (never `NaN`/`Inf` in JSON); `AuditReport.to_json()` enforces `allow_nan=False` and converts stray non-finite floats to JSON `null` (or raises when `strict_finite=True`). |
| **Empty split or `N == 0`** | All | Raise `ValueError` for empty primary arrays or empty `X_id_test`/`X_ood_test`/`X_train`; empty CV fold (`len(train)==0` or `len(val)==0`) raises `ValueError`. Single-split dataset in `splits`/`overlap` returns `PASS`/`WARN` with an explicit `INFO`/`WARNING` finding noting no cross-split pairs exist. |
| **Single-class fold or subject** | `splits`, `calibration` | **Never crash.** `splits`: record in `single_class_splits`, emit `WARNING`. `calibration`: ECE, Brier, and NLL remain well-defined for single-class subjects; record `n_classes_present=1` in `per_subject_ece` and emit `INFO`/`WARNING`. |
| **Severely unequal epochs per subject** | `calibration` | Compute both `pooled_ece` and `subject_macro_ece`; flag `|subject_macro_ece - pooled_ece| > max_pooled_macro_gap` (`WARNING` by default). Subjects below `min_samples_per_subject` are excluded from macro average and listed with a `WARNING`. |
| **High-dimensional `p > n` or singular covariance** | `ood` (`MahalanobisScorer`) | Analytical Ledoit-Wolf shrinkage (`hat_alpha` in `[0, 1]`) and ridge loading guarantee an SPD covariance matrix; Cholesky solve with `eigh` floor fallback prevents `LinAlgError` and `NaN` scores. |
| **Zero-variance / constant features or zero-norm vectors** | `overlap`, `ood` | `overlap`: emit `WARNING`, exclude zero-norm/constant vectors from cosine/Pearson pairing (still checked by exact hash). `ood` Mahalanobis: add `ridge_eps * I_p` jitter floor when $\operatorname{tr}(S)/p \le 10^{-12}$ and emit `WARNING`. `ood` kNN: leave zero-norm rows as zeros without division-by-zero and emit `WARNING`. |
| **Unsorted or overlapping timestamps / invalid intervals (`ends <= starts`)** | `splits`, `overlap` | Unsorted timestamps/intervals are handled transparently via internal sorting. Invalid intervals (`ends[i] <= starts[i]`) raise `ValueError` (exit code `4`). |
| **`k > n_train` in kNN** | `ood` (`KNNScorer`) | Clamp `k_effective_ = min(k, n_train)` and emit a `WARNING` finding documenting the clamp. |
| **Probability normalization tolerance** | `calibration`, `ood` (`MSP`) | Reject probabilities outside `[0, 1]` (beyond `-1e-6` / `1+1e-6`) or rows whose sum deviates from `1.0` by `> 1e-3` with `ValueError`. Small floating-point drift (`<= 1e-3`) is renormalized cleanly. |
