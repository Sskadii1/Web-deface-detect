# Web-deface-detect

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![Playwright](https://img.shields.io/badge/Playwright-Chromium%20Sandboxed-2EAD33?logo=playwright&logoColor=white)
![SQLite](https://img.shields.io/badge/Storage-SQLite%20WAL-003B57?logo=sqlite&logoColor=white)
![CI](https://github.com/Sskadii1/Web-deface-detect/actions/workflows/ci.yml/badge.svg)

A modular, CPU-friendly website change and **suspected defacement** monitoring tool designed for SOC operators. Built with Python, sandboxed Playwright Chromium, transactional SQLite (WAL), deterministic multi-signal diffing, versioned baseline approvals, deduplicated alerting, static offline HTML reporting, and an optional observation-only ML adapter.

> **Verification & Security Boundaries**
> - **`REAL_WORLD_ACCURACY_UNVERIFIED`**: Default detection thresholds are experimental baselines (`EXPERIMENTAL_UNVERIFIED_DEFAULTS`) and have not yet been calibrated against a labeled multi-site SOC corpus. Automated verdicts use *suspected* (`SUSPECTED_DEFACEMENT`) rather than claiming unauthorized compromise.
> - **`NETWORK_ISOLATION_UNVERIFIED`**: Application-layer SSRF/redirect filtering (`route.fetch(max_redirects=0)`) is implemented and verified against local traps, but it cannot fully prevent kernel-level DNS rebinding/TOCTOU on its own. Production deployments **must** enforce out-of-process egress controls (firewall, network namespace, or egress proxy).
> - **Optional ML (`final_model.h5`)**: Disabled by default (`enabled: false`), strictly non-voting (`mode: "observe"`, `ml_voting: false`), and guarded by pre-load HDF5 layer allowlisting (`verify_h5_layer_allowlist()`). See [docs/model-card.md](docs/model-card.md) for provenance, architecture, and limitations.
> - **Licensing note**: `final_model.h5` matches upstream `J4FSec/In0ri` commit `a1fba0d` (observed license: GNU AGPLv3 at that revision). This repository does not yet declare a repository-wide license file.

---

## Key Features

- **TensorFlow-Free Core**: `checker.py` is a thin CLI entrypoint with zero import-time side effects. Help, diagnostics, baseline management, scanning, reporting, and the offline demo run entirely without TensorFlow.
- **Hardened Headless Capture (Playwright Chromium)**: Fresh browser context per scan, `chromium_sandbox=True` (no `--no-sandbox`), TLS verification enforced (`ignore_https_errors=false`), downloads disabled, fixed `1280×720` viewport, bounded full-page capture, and per-scan timeouts (`30s` default).
- **Pre-Connection Network Policy**: Permits only `http`/`https`, forbids userinfo, blocks private/loopback/link-local/metadata IPv4 & IPv6 (including IPv4-mapped IPv6), and intercepts every main-frame navigation, multi-hop `3xx` redirect, iframe, and subresource via `route.fetch(max_redirects=0)` before following.
- **Versioned Baseline Governance**: Draft → review → explicit approval by ID (with approver identity, UTC timestamp, reason, render profile hash, and SHA-256 verification). Rejects approving failed drafts, missing images, or mismatched hashes. Supports audited rollback to previously approved `ARCHIVED` baselines (`baseline_history`). Never auto-learns from the first scan.
- **Multi-Signal Decision Engine**: Separates `capture_status`, `content_verdict` (`NEEDS_BASELINE`, `UNCHANGED`, `CHANGED`, `REVIEW`, `SUSPECTED_DEFACEMENT`, `INCONCLUSIVE`), `ml_status`, and incident state (`CONTENT`, `AVAILABILITY`, `POLICY`). Evaluates viewport/below-fold SSIM, 3-scale **MS-SSIM**, RGB **color JSD**, perceptual dHash, pixel diff ratio, title, full & main visible text, **64-bit Charikar SimHash**, word **3-shingle Jaccard**, normalized DOM skeleton, **DOM $(p, q)$-gram distance**, external links, scripts, iframes, inline script SHA-256 hashes, form actions, Subresource Integrity (SRI) drift, security header degradation (`CSP`/`HSTS`/`XFO`), and configured `important_link_patterns`.
- **Extensible Detector Plugins & Model Backends**: Register custom `SignalDetector` plugins programmatically or via Python entry points (`web_deface_detect.detectors`), and swap inference backends via `ModelBackend` (`KerasH5Backend` or optional lazy-loaded `ONNXModelBackend`). Includes pure-NumPy temperature scaling, ECE, and split conformal prediction with abstention. See [docs/research-architecture.md](docs/research-architecture.md).
- **Confirmation Re-Capture & Coverage Tracking**: Multi-signal takeover candidates trigger a confirmation re-capture. Disagreements or failed re-captures preserve both observations (distinct IDs, HTTP status, timestamps, and initial diff) and never report `UNCHANGED`. Missing or truncated below-the-fold coverage is explicitly marked `VIEWPORT_ONLY` / `BELOW_FOLD_UNCHECKED`.
- **Transactional Alerting & Incident Lifecycle**: Single atomic SQLite transaction (`isolation_level=None`) wraps incident transitions, scan records, `scan_events` (stable `event_id` per transition), and `alert_outbox`. External I/O (HTML report, JSONL, console, webhook) runs strictly post-commit with restart replay. Enforces strict recovery hysteresis (**2 consecutive fully clean `UNCHANGED` scans** on the same baseline with complete coverage).
- **Safe Evidence & Alerting**: Atomic UUID-named artifact writes (`tmp + fsync + os.replace`), query/token/cookie redaction, static HTML reports with strict CSP (`default-src 'none'`), and optional HTTPS webhook delivery (disabled by default, TLS verified, `Idempotency-Key`, HMAC-SHA256 secret from environment, claim locking, permanent `4xx` dead-lettering).
- **Operational Resilience**: Multi-target scheduler with concurrency caps, per-target non-overlap locks, bounded retry/backoff/jitter, explicit `INTERNAL_ERROR` reporting (`EXIT_CODE=5`), JSONL log rotation (`max_jsonl_bytes`), DB size checks, and scheduled evidence retention protecting active baselines and open-incident artifacts (including HTML reports).

---

## Architecture

```mermaid
flowchart LR
    T["Configured HTTP(S) Target"] --> C["capture.py (Playwright Sandbox + Route Policy)"]
    C -->|"Viewport + Bounded Full-Page + DOM"| M["compare.py (SSIM, dHash, Text, DOM, Links)"]
    B["SQLite Approved Baseline"] --> M
    M --> D["decision.py (Multi-Signal Rules + Re-Capture)"]
    C -.->|"Optional, non-voting"| ML["ml.py (H5 Allowlist + Observe-Only)"]
    ML -.-> D
    D --> TX["SQLite Atomic TX: incidents + scans + scan_events + outbox"]
    TX -->|"Post-commit I/O"| R["report.py (Static Escaped HTML, CSP)"]
    TX -->|"Post-commit I/O"| J["events.jsonl (SIEM, Rotating + Replay)"]
    TX -->|"Optional HTTPS"| W["Webhook Outbox (Claim Lock + HMAC)"]
```

---

## Quick Start

### 1. Install Core Dependencies (No TensorFlow Required)

**Ubuntu / WSL2**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-core.txt
python -m playwright install --with-deps chromium
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-core.txt
python -m playwright install chromium
```

*(Alternatively, with `uv`: `uv venv --python 3.12 .venv` and `uv pip install -r requirements-core.txt`.)*

### 2. Verify Environment

```bash
python checker.py --help
python checker.py doctor --json
python checker.py doctor --check-browser --json
python checker.py doctor --config config.example.yaml --json
```

### 3. Run the Self-Contained Offline Demo

No Internet access, external accounts, tokens, GPU, or TensorFlow required:

```bash
python checker.py demo
# Or specify a brand-new non-existent directory:
python checker.py demo --output-dir demo_output_new
```

> **Data Safety**: `demo` creates `--output-dir` atomically with `mkdir(exist_ok=False)` and never removes existing files or directories. Passing an already-existing directory exits with code `2` (`EXIT_CONFIG_ERROR`). Omit `--output-dir` to run inside a fresh temporary directory.

The demo spins up fictional local fixture sites (`site-a`, `site-b`), executes baseline capture/approval, benign clock & banner updates, confirmed defacement with re-capture, restart deduplication, `503` outage isolation, and 2-scan consecutive recovery, then prints paths to the generated static HTML report, diff PNG, `events.jsonl`, and `monitor.db`.

### 4. Optional Isolated ML Verification Environment

Only needed if you want to inspect and run deterministic inference checks against a trusted, hash-verified `final_model.h5` (or install the optional ONNX Runtime extra with `pip install -e ".[onnx]"`):

```bash
python3.12 -m venv .venv-ml
source .venv-ml/bin/activate
pip install -r requirements-ml.txt
pytest tests/test_ml_real_h5.py -m real_ml -v
```

> Legacy HDF5 note: In `tf_keras==2.22.0`, `safe_mode=True` applies only to Keras v3 (`.keras`) archives and is ignored for `.h5` files. `ml.py` enforces an explicit pre-load layer class allowlist via `h5py` (`ALLOWED_H5_LAYER_CLASSES`) before invoking TensorFlow.

---

## Operator Workflow

Copy [config.example.yaml](config.example.yaml) to `config.yaml` and configure authorized HTTP(S) targets (never commit `config.yaml` or secrets):

```bash
# 1. Capture a baseline draft (never auto-approved)
python checker.py baseline --config config.yaml capture --target example-portal

# 2. List baselines and inspect captured screenshots visually
python checker.py baseline --config config.yaml list --target example-portal

# 3. Explicitly approve a baseline by ID
python checker.py baseline --config config.yaml approve \
  --id bl_xxxxxxxxxxxx \
  --by "soc-analyst-01" \
  --reason "Initial approved baseline"

# 4. Roll back to a previously approved ARCHIVED baseline if needed
python checker.py baseline --config config.yaml rollback \
  --target example-portal \
  --by "soc-analyst-01" \
  --reason "Revert unintended baseline update"

# 5. Run a single scan (text or JSON output)
python checker.py scan --config config.yaml --once --target example-portal
python checker.py scan --config config.yaml --once --json

# 6. Run continuous scheduled monitoring
python checker.py watch --config config.yaml

# 7. Export a static HTML report for the latest scan
python checker.py report --config config.yaml --target example-portal --output latest_report.html
python checker.py report --config config.yaml --target example-portal --relative-images --output latest_report.html

# 8. Evaluate a labeled manifest (schema v2.1.0, Protocol A/B, strict independent cal split)
python checker.py evaluate --manifest docs/examples/p5_demo_manifest.json --strict --output eval_report.json --json

# 9. Replay local PNG + HTML/snapshot bundles offline through compare_snapshots + evaluate_diff
python checker.py replay --manifest replay_bundle.json --ablation --output replay_report.json --json

# 10. Evaluate real runtime lifecycle events (OPEN/UPDATE/RECOVERED) with UTC [start, end) monitoring windows
python checker.py lifecycle --events data/events.jsonl --ground-truth gt.json --monitoring-windows windows.json --outages outages.json --json

# 11. P6A offline raw corpus inventory, deterministic Protocol A/B split planning, and lock verification
python checker.py dataset validate --manifest docs/examples/p6a_synthetic_raw_corpus.json --json
python checker.py dataset split --manifest docs/examples/p6a_synthetic_raw_corpus.json --protocol protocol_b_new_sites --seed 42 --output split_plan.json --lock-output split_lock.json --json
python checker.py dataset verify-lock --lock split_lock.json --manifest docs/examples/p6a_synthetic_raw_corpus.json --json
```

> **Evaluation Contract Notes**:
> - `baseline_score` must be finite and normalized in `[0, 1]`; binary `label` must be integer `0` or `1`.
> - `pr_auc` reports **tie-aware step Average Precision** (`STEP_AVERAGE_PRECISION_TIE_AWARE`), invariant to row ordering inside tied scores.
> - `ml_logits` in `evaluate` must be finite binary pairs `[clean, defaced]` across all evaluated rows. The unmapped 5-output `final_model.h5` is **never** sliced to binary logits and remains observe-only.
> - Use a separate `cal` split (`--strict`) to fit conformal quantile $\hat{q}$ after freezing temperature $T$ on `val`. `--strict` forbids `--no-temporal-check`, rejects single-class `val` splits, requires monitoring windows to match the exact test cohort, and reports `null` for missing per-mode telemetry.
> - In `evaluate`, `operational_false_alerts_per_site_day` is **deprecated** (kept for backward compatibility); use `simulated_false_alerts_per_valid_site_day` for prediction-derived reports, and `checker.py lifecycle` for real operational metrics from runtime events.
> - `hybrid` is a fused ranking score, not a calibrated probability; its `ece`, `conformal_coverage`, and `conformal_abstain_rate` are explicitly reported as `null` (`NOT_CALIBRATED`).
> - Raw unscored corpus schema & synthetic examples (no real data): [docs/schemas/raw_corpus_manifest.schema.json](docs/schemas/raw_corpus_manifest.schema.json), [docs/examples/p6a_synthetic_raw_corpus.json](docs/examples/p6a_synthetic_raw_corpus.json), and [docs/examples/p6_manifest_template.json](docs/examples/p6_manifest_template.json).

### Extending With Custom Detectors

```python
from web_deface_detect.detectors import DetectorRegistry, SignalFinding

class BrandKeywordDetector:
    name = "brand_keyword"

    def detect(self, ctx):
        if "unauthorized-mirror" in ctx.current_snapshot.visible_text.lower():
            return [SignalFinding(detector=self.name, reason_code="MIRROR_KEYWORD", severity="HIGH")]
        return []

registry = DetectorRegistry()
registry.register(BrandKeywordDetector())
```

Third-party packages can also expose detectors under the `web_deface_detect.detectors` entry-point group. See [docs/research-architecture.md](docs/research-architecture.md) for mathematical details and plugin authoring instructions.

### Migrating Legacy Logs

Convert legacy `log-deface.json` arrays into versioned JSONL while preserving the original file untouched:

```bash
python checker.py migrate-legacy-log \
  --input log-deface.json \
  --output data/legacy_migrated.jsonl
```

Legacy numeric scores are flagged as uncalibrated because the original script resized to `500×500`, double-normalized (`/ 255.0`), and read raw inverted logit index `0`.

---

## CLI Exit Codes

| Exit Code | Meaning |
| :---: | :--- |
| `0` | Success (including valid observations of `HTTP 503`, `403`, or `UNCHANGED`) |
| `1` | General error |
| `2` | Missing or invalid configuration |
| `3` | ML startup check failed when `ml.require_ml: true` |
| `4` | Baseline operation error (invalid ID, failed draft, wrong target, missing/tampered image) |
| `5` | Internal worker exception or browser launch check failure (`doctor --check-browser`) |
| `10` | At least one target returned `SUSPECTED_DEFACEMENT` |

---

## Event Schema (JSONL)

Each line in `events.jsonl` conforms to schema version `1.0.0`. Example excerpt from a verified local demo run:

```json
{
  "event_schema_version": "1.0.0",
  "event_id": "evt_248ea91ebe1b",
  "scan_id": "scn_0290e960b308",
  "target_id": "site-a",
  "timestamp_utc": "2026-12-19T18:44:09+00:00",
  "capture_status": "OK",
  "content_verdict": "SUSPECTED_DEFACEMENT",
  "ml_status": "DISABLED",
  "reason_codes": [
    "TITLE_CHANGED",
    "VISUAL_MAJOR_CHANGE",
    "MAIN_CONTENT_MAJOR_CHANGE",
    "DOM_STRUCTURE_CHANGED",
    "BELOW_FOLD_CHANGE",
    "DEFACEMENT_KEYWORD_IN_ADDED_TEXT",
    "SUSPICIOUS_LINK_ADDED",
    "MULTI_SIGNAL_TAKEOVER_CONFIRMED"
  ],
  "scores": {
    "viewport_ssim": 0.001685,
    "phash_distance": 33,
    "changed_pixel_ratio": 1.0,
    "text_similarity": 0.290196,
    "dom_similarity": 0.555556
  },
  "baseline_id": "bl_740a5cfcd073",
  "incident_id": "inc_2e0ae45ea559",
  "incident_kind": "CONTENT",
  "incident_action": "OPEN",
  "recapture_used": true,
  "duration_ms": 2546
}
```

---

## Docker & CI

- **Image design**: [Dockerfile](Dockerfile) builds on `python:3.12-slim` with pinned Playwright + matching Chromium, runs as non-root (`monitor`, UID `10001`), sets `WEB_DEFACE_DATA_DIR=/data` for read-only `/app` deployments, and excludes `*.h5` weights and operator data via [.dockerignore](.dockerignore). Mount `final_model.h5` read-only (`:ro`) only if optional ML observation is needed.
- **Compose**: [docker-compose.yml](docker-compose.yml) sets `read_only: true`, `no-new-privileges:true`, `cap_drop: [ALL]`, resource limits, and a `/data` volume.
- **Linux verification script**:

```bash
bash scripts/verify_docker_linux.sh
```

> Docker runtime verification is marked `BLOCKED` on the development host because `docker` was not installed on Windows or WSL2. See [docs/verification.md](docs/verification.md).

---

## Testing & Benchmarks

```bash
# Lint
ruff check src tests checker.py scripts/benchmark_watch.py

# Unit & integration tests (no browser, no TensorFlow)
pytest -m "not e2e and not real_ml" -v

# P4.5 independent review regression suite
pytest -v tests/test_p45_review.py

# End-to-end tests with real sandboxed Playwright Chromium on local fixtures
pytest -m e2e -v

# Repeatable short watch-mode soak benchmark (local fixtures)
python scripts/benchmark_watch.py --cycles-per-target 20 --output benchmark_watch_soak.json

# Optional real HDF5 model verification (inside isolated .venv-ml)
pytest tests/test_ml_real_h5.py -m real_ml -v
```

### Latest Verified Results (P4.5)

- **Lint**: `ruff check` — All checks passed.
- **Core (`not e2e and not real_ml`)**: `68 passed, 0 failed, 0 skipped` (includes `15/15` in `tests/test_p45_review.py`).
- **Chromium E2E (`e2e`, `chromium_sandbox=True`)**: `5 passed, 0 failed, 0 skipped` (includes multi-hop `302`/subresource/iframe pre-connection checks, full CLI subprocess lifecycle, and `doctor --check-browser`).
- **Real H5 (`real_ml`, isolated `.venv-ml`)**: `1 passed, 0 failed, 0 skipped`.
- **Short watch soak (`20 cycles × 2 targets = 40 scans`)**: `exit=0`, `0` errors, `0` leftover Chromium processes, `p50=1328.0 ms`, `p95=1500.0 ms`, recursive process-tree peak `208.22 MiB` USS.

Full verification matrix and known limitations: [docs/verification.md](docs/verification.md).

---

## Project Structure

```text
.
├── checker.py                 # Thin CLI entrypoint (zero import side effects)
├── config.example.yaml        # Sample configuration (no secrets or real targets)
├── src/web_deface_detect/
│   ├── alerts.py              # Console, rotating JSONL replay, webhook outbox, legacy migrator
│   ├── capture.py             # Sandboxed Playwright capture & multi-hop route policy
│   ├── cli.py                 # CLI commands and exit codes
│   ├── compare.py             # SSIM, dHash, text, DOM, link & coverage comparison
│   ├── config.py              # YAML validation & render profile hashing
│   ├── decision.py            # Rule-based decision engine
│   ├── demo.py                # Self-contained offline demo
│   ├── engine.py              # Atomic TX orchestration, re-capture & post-commit I/O
│   ├── evidence.py            # Atomic UUID-named storage & disk checks
│   ├── fixture_server.py      # Fictional stateful local HTTP fixtures
│   ├── incidents.py           # Incident deduplication & strict recovery hysteresis
│   ├── ml.py                  # Optional observe-only ML adapter + HDF5 layer allowlist
│   ├── network_policy.py      # URL/IPv4/IPv6/metadata validation & redaction
│   ├── report.py              # Static escaped HTML report generator (strict CSP)
│   ├── scheduler.py           # Multi-target scheduler, fault isolation & retention
│   └── storage.py             # SQLite WAL repository, v1→v2 migrations & retention
├── tests/                     # Core, P4.5 review, regression, E2E & real ML tests
├── scripts/                   # Linux Docker verifier & watch soak benchmark
├── docs/                      # Model card & verification report
├── Dockerfile & docker-compose.yml
├── pyproject.toml
├── requirements-core.txt
└── requirements-ml.txt
```

---

## Troubleshooting

- **`chromium_sandbox must remain true` / Chromium fails inside Docker**: Run as the non-root `monitor` user (`10001:10001`) with default seccomp/userns support instead of disabling the sandbox.
- **`POLICY_BLOCKED` / `BLOCKED_LOOPBACK_IP`**: Default SSRF protection. Loopback allowances exist only for isolated tests/demos via the `WEB_DEFACE_TEST_ALLOW_ENDPOINTS` environment variable (literal loopback `host:port` only; never read from `config.yaml`).
- **`NEEDS_BASELINE` after changing viewport or color scheme**: Baselines are bound to `render_profile_hash`. Capture and approve a new baseline for the updated render profile.
- **Additional documentation**: [docs/research-architecture.md](docs/research-architecture.md) · [docs/model-card.md](docs/model-card.md) · [docs/verification.md](docs/verification.md)
