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

## 4. Reproducible Evaluation Harness (`checker.py evaluate`) & Offline Replay (`checker.py replay`)

Manifest schema: [schemas/evaluation_manifest.schema.json](schemas/evaluation_manifest.schema.json) (v`2.0.0`). Example synthetic manifest: [examples/p5_demo_manifest.json](examples/p5_demo_manifest.json).

### 4.1 Strict Split Protocol & Anti-Leakage Controls

`eval_harness.py` supports four splits (`train`, `val`, `cal`, `test`) and two distinct protocols:

- **Protocol B (`protocol_b_new_sites`, default)**: unseen sites across all splits with independent clean baselines approved before observations/incidents.
- **Protocol A (`protocol_a_known_sites_future`)**: future observations on known sites using previously approved past baselines (`enforce_temporal=True` is mandatory).

Mandatory checks before computing metrics (`SPLIT_LEAKAGE_DETECTED` with `checked_samples` and `rejected_samples`):

1. **Schema & column integrity**: rejects unknown split names (JSON & JSONL), invalid/duplicate `sample_id`, invalid `site_id`, missing/naive `timestamp_utc`, missing/unreadable `image_path` (resolved relative to manifest directory), non-binary `label`, non-finite or out-of-`[0, 1]` `baseline_score`, partial `ml_logits` columns, and non-binary/non-finite `ml_logits` (never slices 5-output unmapped H5 logits).
2. **Site disjointness** (Protocol B) and **temporal ordering** (`train <= val <= cal <= test`).
3. **Cross-split exact `content_sha256`**, **`incident_id`**, and **64-bit `dHash` near-duplicate** ($\text{Hamming} \le 4$) isolation.
4. **Baseline temporal causality**: verifies `baseline_approved_at_utc <= timestamp_utc` and `baseline_approved_at_utc <= incident_started_at_utc`.

### 4.2 Calibration & Hybrid Contract

- `val` tunes decision thresholds and freezes temperature $T$.
- `cal` (required under `--strict` when ML logits are present) fits conformal quantile $\hat{q}$ using exact order statistic $r = \lceil (n + 1)(1 - \alpha) \rceil$ (`rank > n` → `1.0`; `rank == n` → largest finite score).
- Legacy manifests without `cal` report `conformal_source: "val_reused_descriptive_only"` and `descriptive_only: true`. Even with `cal`, `coverage_guarantee_claimed` remains `false` under potential temporal/domain shift.
- `hybrid` is a fused ranking score, not a calibrated probability: `ece`, `conformal_coverage`, and `conformal_abstain_rate` are `null` (`calibration_status: "NOT_CALIBRATED"`).

### 4.3 Reported Metrics

Each mode (`baseline_only`, `ml_only`, `hybrid`) reports:

- Scan-level confusion matrix (`tp`, `fp`, `fn`, `tn`), `precision`, `recall`, `f1`, `pr_auc`, `site_count`, `site_days`, `observation_window_hours`, `false_positives_per_site_day`, `inconclusive_rate`, and per-mode `detection_latency_ms` (`null` with `not_measured_per_mode` in `--strict` mode if only shared latency exists).
- Incident-level metrics (`true_incidents`, `detected_incidents`, `unique_open_alerts`, `false_alerts_per_site_day`, `time_to_first_open_sec`).
- Conformal abstention breakdown (`abstain_count`, `abstain_rate`, `coverage`, overall metrics with abstentions treated as non-alerts, and separate `decided_subset` metrics).
- Deterministic site-cluster bootstrap 95% CI when `site_count >= 10` (`INSUFFICIENT_SITES` otherwise).

### 4.4 Offline Replay & Feature Usage Audit

`checker.py replay --manifest replay_bundle.json --ablation --json` runs the real `compare_snapshots()` and `evaluate_diff()` functions offline (zero network access), records `score_source: "runtime_replay"`, `scoring_function_version`, `config_hash`, and `git_sha`, checks runtime-vs-replay verdict parity, and compares feature groups on the exact same sample set **without** adding arbitrary weights to `decision.py`.

**Current Feature Usage Audit (`replay.py`):**

- **Active in `decision.py`**: `viewport_ssim`, `below_fold_ssim`, `phash_distance`, `changed_pixel_ratio`, `title_changed`, `text_similarity`, `main_text_similarity`, `dom_similarity`, `added_iframes`, `added_external_links`, `added_scripts`, `important_links_changed`, `defacement_keyword_hits_added`, `added_inline_script_hashes`, `added_form_actions`, `sri_removed_scripts`, `degraded_security_headers`, `plugin_findings`.
- **Telemetry-only (not yet gating `decision.py` pending real-world ablation)**: `ms_ssim`, `color_jsd`, `dom_pqgram_similarity`, `text_simhash_similarity`, `text_shingle_jaccard`.
