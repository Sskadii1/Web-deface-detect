# Research Architecture & Extensible Detection Framework

This document explains the peer-reviewed academic foundations behind **Web-deface-detect v2**, the mathematical definitions implemented in pure Python/NumPy (with zero mandatory `scipy`, `torch`, or `onnxruntime` runtime dependencies), the open plugin extension API, and the leakage-checked evaluation protocol.

> **Verification Boundary**: All default thresholds remain marked `EXPERIMENTAL_UNVERIFIED_DEFAULTS` (`REAL_WORLD_ACCURACY_UNVERIFIED`) until calibrated on a labeled, multi-site SOC corpus via `checker.py evaluate`. Optional ML adapters remain disabled and strictly non-voting (`enabled: false`, `mode: "observe"`, `ml_voting: false`) by default.

---

## 1. Peer-Reviewed Foundations & Module Mapping

| Module | Method | Primary Reference | Role in Pipeline |
| :--- | :--- | :--- | :--- |
| `detectors/visual_msssim.py` | 3-Scale MS-SSIM | Wang, Simoncelli & Bovik (*IEEE Asilomar*, 2003); Wang, Bovik, Sheikh & Simoncelli (*IEEE TIP* 13(4), 2004) | Multi-scale luminance, contrast, and structure comparison respecting dynamic ignore masks |
| `detectors/visual_msssim.py` | RGB Histogram JSD | Lin (*IEEE TIT* 37(1), 1991) | Detects chromatic takeover shifts (e.g., red/dark banner overlays) complementing grayscale SSIM |
| `detectors/dom_pqgram.py` | Ordered-Labeled Tree $(p, q)$-Gram Distance | Augsten, Böhlen & Gamper (*ACM TODS* 35(1), 2010; *VLDB*, 2005) | Structural DOM similarity resistant to text noise and sensitive to structural injection/replacement |
| `detectors/text_simhash.py` | 64-bit Charikar SimHash & $k$-Shingle Jaccard | Charikar (*ACM STOC*, 2002); Broder (*SEQUENCES*, 1997) | Reordering-tolerant near-duplicate text fingerprinting and exact local phrase overlap |
| `detectors/supply_chain.py` | Inline script hashing, form action drift, SRI & security header checks | Nikiforakis et al. (*ACM CCS*, 2012); W3C SRI / CSP specifications | Catches silent client-side compromises even when visual `SSIM == 1.0` |
| `calibration.py` | Temperature Scaling & ECE | Guo, Pleiss, Sun & Weinberger (*ICML*, 2017) | Calibrates overconfident neural network logits without changing argmax accuracy |
| `calibration.py` | Split Conformal Prediction | Angelopoulos & Bates (*FnTML* 16(4), 2023) | Finite-sample coverage guarantee producing prediction sets and explicit abstention when $|C(x)| \neq 1$ |
| `ml.py` | Pluggable `ModelBackend` (`KerasH5Backend`, `ONNXModelBackend`) | Inspired by Borgolte, Kruegel & Vigna (*USENIX Security*, 2015); Nguyen, Hoang & Nguyen (*IJACSA* 12(7), 2021) | Decouples visual/text anomaly detectors from specific ML serialization formats |
| `eval_harness.py` | Site-disjoint, temporal & perceptual near-duplicate split verifier | Standard anti-leakage ML evaluation practice | Prevents inflated metrics from cross-split site or screenshot leakage |

---

## 2. Mathematical Formulations

### 2.1 Multi-Scale Structural Similarity (MS-SSIM) & Color JSD

Given grayscale luminance arrays $X, Y$ extracted from aligned RGB viewports with ITU-R BT.601 weights and optional boolean ignore mask $M$, each scale computes tiled luminance $l_j$ and contrast-structure $cs_j$:

$$l_j(a, b) = \frac{2\mu_a\mu_b + C_1}{\mu_a^2 + \mu_b^2 + C_1}, \qquad cs_j(a, b) = \frac{2\sigma_{ab} + C_2}{\sigma_a^2 + \sigma_b^2 + C_2}$$

with $C_1 = (0.01 \cdot 255)^2$ and $C_2 = (0.03 \cdot 255)^2$. Images and masks are downsampled $2\times$ between scales (mean pooling for pixels, logical-any for ignore masks). Using normalized 3-scale weights $\mathbf{w} = [0.2856, 0.4488, 0.2656]$ (renormalized over available scales):

$$\text{MS-SSIM}(X, Y) = l_M^{w_M} \prod_{j=1}^{M} cs_j^{w_j} \in [0, 1]$$

For each RGB channel histogram $P_c, Q_c$ (32 bins over $[0, 255]$, excluding masked pixels) with midpoint $M_c = \frac{1}{2}(P_c + Q_c)$:

$$\text{color\_jsd} = \frac{1}{3} \sum_{c \in \{R,G,B\}} \left[ \frac{1}{2} D_{\text{KL}}(P_c \| M_c) + \frac{1}{2} D_{\text{KL}}(Q_c \| M_c) \right] \in [0, 1]$$

using base-2 logarithm so `color_jsd` is strictly bounded in $[0, 1]$.

### 2.2 DOM $(p, q)$-Gram Distance

After stripping non-structural tags (`<script>`, `<style>`, `<noscript>`, `<svg>`, `<path>`), each node is labeled by lowercase tag name plus optional `[role=...]`. With default parameters $p = 2, q = 3$, the profile $P$ is a sorted multiset (bag) of $(p + q)$-tuples formed by shifting ancestor labels through a stem register of length $p$ and child labels through a sibling register of length $q$ padded with `"*"`. The normalized metric distance and similarity are:

$$D_{pq}(P_1, P_2) = 1 - \frac{2 |P_1 \cap P_2|}{|P_1| + |P_2|}, \qquad S_{pq}(P_1, P_2) = 1 - D_{pq}(P_1, P_2) \in [0, 1]$$

### 2.3 Charikar 64-Bit SimHash & Word $k$-Shingle Jaccard

Visible text is tokenized into lowercase alphanumeric words (Unicode-aware for Latin/Vietnamese text) and grouped into contiguous word $k$-shingles ($k = 3$). Each unique shingle is hashed deterministically to 64 bits via `BLAKE2b(digest_size=8)`. Bit accumulator vector $\mathbf{v} \in \mathbb{Z}^{64}$ adds $+f_s$ for bit `1` and $-f_s$ for bit `0` (where $f_s$ is shingle frequency). The fingerprint bit $i$ is `1` iff $v_i > 0$.

$$\text{simhash\_similarity}(h_a, h_b) = 1 - \frac{\text{popcount}(h_a \oplus h_b)}{64}$$

### 2.4 Client-Side Supply-Chain & Security Header Drift

Even when visual pixels remain identical (`viewport_ssim == 1.0`), `detectors/supply_chain.py` detects:

- `INLINE_SCRIPT_ADDED` (`HIGH`): SHA-256 of whitespace-normalized inline `<script>` bodies.
- `FORM_ACTION_CHANGED` (`HIGH`): added/modified `<form action="...">` targets (URL-redacted).
- `SCRIPT_SRI_REMOVED` (`HIGH`): existing `<script src=...>` whose Subresource Integrity (`integrity`) attribute was removed or altered.
- `SECURITY_HEADER_DEGRADED` (`MEDIUM`): removal or weakening of `Content-Security-Policy` (new `'unsafe-inline'`, `'unsafe-eval'`, or wildcard directives), `Strict-Transport-Security` (decreased `max-age`), or `X-Frame-Options` (`DENY` → `SAMEORIGIN`/`ALLOWALL`).

All four map to `REVIEW` (never `UNCHANGED`), and the first three (`INLINE_SCRIPT_ADDED`, `FORM_ACTION_CHANGED`, `SCRIPT_SRI_REMOVED`) are included in `HIGH_RISK_REVIEW_REASONS` for `CONTENT` incident escalation.

### 2.5 Temperature Scaling & Split Conformal Prediction

For raw logits $\mathbf{z} \in \mathbb{R}^C$ and positive temperature $T > 0$ fitted on a held-out validation split by minimizing negative log-likelihood (log-space grid + golden-section search):

$$\hat{p}_c(\mathbf{z}; T) = \frac{\exp(z_c / T)}{\sum_{j=1}^{C} \exp(z_j / T)}$$

Expected Calibration Error (ECE) over $B = 15$ equal-width confidence bins:

$$\text{ECE} = \sum_{m=1}^{B} \frac{|B_m|}{n} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$

Split Conformal Prediction uses nonconformity scores $s_i = 1 - \hat{p}_{y_i}(x_i)$ on the calibration split of size $n$ and finite-sample quantile $\hat{q}$ at level $\lceil (n + 1)(1 - \alpha) \rceil / n$:

$$C(x) = \{ c \in \{0, \dots, C-1\} : 1 - \hat{p}_c(x) \le \hat{q} \}$$

If $|C(x)| = 0$, the ML adapter abstains with `ML_CONFORMAL_EMPTY`; if $|C(x)| > 1$, it abstains with `ML_CONFORMAL_AMBIGUOUS`.

---

## 3. Open Plugin Architecture (`SignalDetector`)

Third-party or organization-specific detectors can be plugged in programmatically or discovered automatically via Python entry points (`web_deface_detect.detectors`):

```python
from web_deface_detect.detectors import (
    DetectorContext,
    DetectorRegistry,
    SignalFinding,
)

class CryptoMinerKeywordDetector:
    name = "crypto_miner_keywords"

    def detect(self, ctx: DetectorContext) -> list[SignalFinding]:
        text = (ctx.current_snapshot.visible_text or "").lower()
        if "coinhive" in text:
            return [
                SignalFinding(
                    detector=self.name,
                    reason_code="CRYPTOMINER_SIGNATURE_DETECTED",
                    severity="HIGH",
                    detail="Detected legacy cryptominer signature in rendered text",
                )
            ]
        return []

registry = DetectorRegistry()
registry.register(CryptoMinerKeywordDetector())
```

To expose a plugin from an external package's `pyproject.toml`:

```toml
[project.entry-points."web_deface_detect.detectors"]
crypto_miner = "my_pkg.detectors:CryptoMinerKeywordDetector"
```

Call `registry.discover_entry_points()` and pass `detector_registry=registry` to `MonitorEngine(...)` or `compare_snapshots(...)`. Plugin exceptions are isolated and emitted as `PLUGIN_DETECTOR_ERROR` (`LOW`) so a faulty plugin never crashes monitoring.

---

## 4. Reproducible Evaluation Harness (`checker.py evaluate`), Lifecycle Evaluation & Offline Replay (`checker.py replay`)

Manifest schema: [schemas/evaluation_manifest.schema.json](schemas/evaluation_manifest.schema.json) (v`2.1.0`). Example synthetic manifests: [examples/p5_demo_manifest.json](examples/p5_demo_manifest.json) and [examples/p6_manifest_template.json](examples/p6_manifest_template.json).

### 4.1 Strict Split Protocol, Anti-Leakage & Field Coverage Accounting

`eval_harness.py` supports four splits (`train`, `val`, `cal`, `test`) and two distinct protocols:

- **Protocol B (`protocol_b_new_sites`, default)**: unseen sites across all splits with independent clean baselines approved before observations/incidents.
- **Protocol A (`protocol_a_known_sites_future`)**: requires every test site to have prior history in `train`/`val`/`cal` (`enforce_temporal=True` is mandatory). Reports `protocol_a_site_history` separating `test_sites_seen_in_train` from `test_sites_first_seen_in_val_or_cal_only`.

`validate_no_split_leakage()` counts `total_violation_count` independently of the 25-example `details` display cap and reports exact `field_coverage` (`present`, `missing`, `checked`, `all_present`) for `baseline_approved_at_utc`, `content_sha256`, `incident_id`, `dhash`, and `image_path`. Flags such as `content_hash_checked` and `baseline_causality_checked` are `true` **only** when every sample in the manifest has valid evidence. When `content_path` is absent, `content_hash_verification_mode` explicitly records `format_only_not_hashed_from_bytes`. When `image_path` is present, its `dHash` is recomputed and checked against any supplied `dhash`.

### 4.2 Metrics, Tie-Aware Step AP & Conformal Policies

- **`pr_auc` (`STEP_AVERAGE_PRECISION_TIE_AWARE`)**: integrates one step per distinct score threshold (including the full tie group at once), making AP strictly invariant to sample ordering inside tied scores. Returns `null` when test has zero positives.
- **Single-class `val` guard**: `--strict` rejects single-class `val`; legacy mode falls back safely to `0.5` (`SINGLE_CLASS_VAL_FALLBACK`) rather than `0.0`.
- **Two explicit conformal policies** in `abstention_breakdown`:
  1. `overall_with_abstention_as_non_alert`: threshold-gated prediction when `|C(x)| == 1`, non-alert on abstention.
  2. `overall_conformal_singleton_policy`: singleton class `c` directly when `|C(x)| == 1`, non-alert on abstention.
  Both include their own confusion matrices, `incident_metrics`, and `cluster_ci_95`, plus `singleton_threshold_disagreement_count`.
- **Simulated vs operational incident evaluation**: Monitoring and outage windows are half-open UTC intervals `[start, end)`; ground-truth incidents are inclusive `[started_at_utc, ended_at_utc]` (or open-ended when `ended_at_utc` is omitted). `eval_harness.py` exposes `simulated_false_alerts_per_valid_site_day` (`SIMULATED_FROM_PREDICTIONS_NOT_RUNTIME_EVENTS`) and marks `operational_false_alerts_per_site_day` as **deprecated** for backward compatibility. Real operational metrics come from `checker.py lifecycle` (`src/web_deface_detect/lifecycle_eval.py`), which enforces `(site_id, incident_id, event_id)` uniqueness, rejects conflicting ID reuse, rejects uncovered `OPEN` events and overlapping unattributed ground-truth intervals, distinguishes `observed`/`partial`/`unobserved` incidents, and distinguishes confirmed empty `[]` ground truth from missing `None`.
- **Offline raw corpus prep (`dataset_prep.py` / `checker.py dataset`)**: Separates unscored raw corpus manifests ([raw_corpus_manifest.schema.json](schemas/raw_corpus_manifest.schema.json)) from scored evaluation manifests, quarantines capture errors/unclear rights/missing baselines (never converting errors to clean), separates `synthetic` from `authorized_real` counts, plans permutation-invariant Protocol A/B splits without loosening constraints, and verifies post-lock integrity via `verify-lock`.
- **`publication_readiness`**: always explicitly lists blocking reasons (including `REAL_WORLD_ACCURACY_UNVERIFIED`, missing baseline approval dates, descriptive-only calibration, missing monitoring windows, or `< 10` sites for cluster CI).

### 4.3 Replay Provenance & Leave-One-Group-Out Pipeline Ablation

`checker.py replay --manifest replay_bundle.json --ablation --json` records `manifest_sha256`, per-artifact SHA-256 hashes, full `ThresholdsConfig` + plugin `name`/`version`/`config` inside `config_hash`, and `git_sha`. `runtime_parity.all_matched` is `null` if no/partial `runtime_verdict` values were provided, `false` on any mismatch, and `true` only when every sample was checked and matched.

`ablation` clearly separates descriptive single-signal scoring (`single_signal_descriptive`) from **`pipeline_leave_one_group_out`** (`full_pipeline`, `without_visual`, `without_text`, `without_dom`, `without_supply_chain`) re-running `evaluate_diff()` on the exact same replay set.

**Current Feature Usage Audit (`replay.py`):**

- **Active in `decision.py`**: `viewport_ssim`, `below_fold_ssim`, `phash_distance`, `changed_pixel_ratio`, `title_changed`, `text_similarity`, `main_text_similarity`, `dom_similarity`, `added_iframes`, `added_external_links`, `added_scripts`, `important_links_changed`, `defacement_keyword_hits_added`, `added_inline_script_hashes`, `added_form_actions`, `sri_removed_scripts`, `degraded_security_headers`, `plugin_findings`.
- **Telemetry-only (not yet gating `decision.py` pending real-world ablation)**: `ms_ssim`, `color_jsd`, `dom_pqgram_similarity`, `text_simhash_similarity`, `text_shingle_jaccard`.
