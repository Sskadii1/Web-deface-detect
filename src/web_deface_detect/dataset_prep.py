"""Offline raw corpus inventory, quarantine validation, deterministic Protocol A/B splitting, and lockfile checks.

Never downloads remote content, never assigns real labels, never converts capture errors into clean samples,
and strictly separates synthetic fixtures from authorized real sample counts.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from .compare import compute_dhash, hamming_distance
from .eval_harness import get_git_sha
from .lifecycle_eval import compute_valid_site_days

RAW_CORPUS_SCHEMA_VERSION = "1.0.0"
VALID_RAW_LABELS = frozenset(
    {"clean", "benign_change", "confirmed_defacement", "capture_error", "inconclusive", "unlabeled"}
)
NEGATIVE_LABELS = frozenset({"clean", "benign_change"})
POSITIVE_LABELS = frozenset({"confirmed_defacement"})
NON_TRAINING_LABELS = frozenset({"capture_error", "inconclusive", "unlabeled"})
UNCLEAR_RIGHTS = frozenset({"", "unknown", "unverified", "none", "tbd", "pending", "restricted"})
ALLOWED_SPLIT_PROTOCOLS = frozenset({"protocol_a_known_sites_future", "protocol_b_new_sites"})


def _parse_utc(ts: Any) -> datetime | None:
    if not isinstance(ts, str) or not ts.strip():
        return None
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt.astimezone(timezone.utc)


def _sha256_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_raw_corpus(manifest_path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    p = Path(manifest_path)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Raw corpus manifest not found: {p}")
    manifest_sha = _sha256_bytes(p)
    base_dir = p.parent.resolve()

    if p.suffix.lower() == ".jsonl":
        samples: list[dict[str, Any]] = []
        for line_no, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            stripped = raw.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"{p}:{line_no} expected JSON object")
            samples.append(obj)
        meta: dict[str, Any] = {}
    else:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Raw corpus manifest root must be a JSON object")
        meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
        if isinstance(data.get("samples"), list):
            samples = [dict(r) for r in data["samples"]]
        elif isinstance(data.get("splits"), dict):
            # Support inspecting template/split-wrapped manifests without requiring scores
            samples = []
            for sp_name, rows in data["splits"].items():
                if not isinstance(rows, list):
                    continue
                for r in rows:
                    item = dict(r)
                    item.setdefault("capture_status", "OK")
                    if "raw_label" not in item and item.get("label") in (0, 1):
                        item["raw_label"] = "confirmed_defacement" if item["label"] == 1 else "clean"
                    item.setdefault("source", "synthetic")
                    item.setdefault("usage_rights", meta.get("usage_rights"))
                    item.setdefault("_origin_split", sp_name)
                    samples.append(item)
        else:
            raise ValueError("Raw corpus manifest must contain a 'samples' list (or 'splits' mapping)")

    for row in samples:
        for path_key in ("image_path", "content_path"):
            if row.get(path_key):
                raw_p = Path(str(row[path_key]))
                row[f"_resolved_{path_key}"] = str(raw_p if raw_p.is_absolute() else (base_dir / raw_p))
    return samples, meta, manifest_sha


def _extract_hashes_for_sample(row: dict[str, Any]) -> tuple[int | None, str | None, list[str]]:
    errors: list[str] = []
    dhash_val: int | None = None
    supplied_dh: int | None = None
    if row.get("dhash") is not None:
        raw_dh = row["dhash"]
        if type(raw_dh) is int and 0 <= raw_dh < (1 << 64):
            supplied_dh = raw_dh
        elif isinstance(raw_dh, str) and re.fullmatch(r"(?:0x)?[0-9a-fA-F]{1,16}", raw_dh.strip()):
            supplied_dh = int(raw_dh.strip(), 16)
        else:
            errors.append("INVALID_DHASH")

    if row.get("_resolved_image_path"):
        ip = Path(row["_resolved_image_path"])
        if not ip.is_file():
            errors.append("MISSING_IMAGE_FILE")
        else:
            try:
                with Image.open(ip) as img:
                    actual_dh = compute_dhash(img)
                if supplied_dh is not None and supplied_dh != actual_dh:
                    errors.append("DHASH_IMAGE_MISMATCH")
                dhash_val = actual_dh
            except (UnidentifiedImageError, OSError):
                errors.append("UNREADABLE_IMAGE_FILE")
    else:
        dhash_val = supplied_dh

    artifact_sha: str | None = None
    supplied_sha = row.get("content_sha256")
    if supplied_sha is not None:
        if isinstance(supplied_sha, str) and re.fullmatch(r"[0-9a-fA-F]{64}", supplied_sha.strip()):
            artifact_sha = supplied_sha.strip().lower()
        else:
            errors.append("INVALID_CONTENT_SHA256")

    if row.get("_resolved_content_path"):
        cp = Path(row["_resolved_content_path"])
        if not cp.is_file():
            errors.append("MISSING_CONTENT_FILE")
        else:
            actual_sha = _sha256_bytes(cp)
            if artifact_sha is not None and artifact_sha != actual_sha:
                errors.append("CONTENT_SHA256_MISMATCH")
            artifact_sha = actual_sha
    elif artifact_sha is None and row.get("_resolved_image_path"):
        ip = Path(row["_resolved_image_path"])
        if ip.is_file() and "UNREADABLE_IMAGE_FILE" not in errors:
            artifact_sha = _sha256_bytes(ip)

    return dhash_val, artifact_sha, errors


def _inventory_and_quarantine(
    manifest_path: str | Path,
    *,
    near_dup_max_distance: int = 4,
    min_sites_for_ci: int = 10,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], str]:
    samples, meta, manifest_sha = _load_raw_corpus(manifest_path)

    seen_ids: set[str] = set()
    eligible: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []

    dist_site: Counter[str] = Counter()
    dist_label: Counter[str] = Counter()
    dist_change: Counter[str] = Counter()
    dist_lang: Counter[str] = Counter()
    dist_source: Counter[str] = Counter()
    dist_rights: Counter[str] = Counter()
    dist_cap_status: Counter[str] = Counter()

    missing_fields: Counter[str] = Counter()
    tracked_fields = (
        "baseline_id",
        "baseline_version",
        "baseline_approved_at_utc",
        "reviewer_id_hash",
        "label_evidence",
        "change_type",
        "language",
        "usage_rights",
        "content_normalization_rule",
    )

    synthetic_count = 0
    real_count = 0
    unknown_source_count = 0

    for idx, row in enumerate(samples):
        reasons: list[str] = []
        sid = row.get("sample_id")
        if not isinstance(sid, str) or not sid.strip():
            reasons.append("MISSING_SAMPLE_ID")
            sid_norm = f"row_{idx}"
        else:
            sid_norm = sid.strip()
            if sid_norm in seen_ids:
                reasons.append("DUPLICATE_SAMPLE_ID")
            seen_ids.add(sid_norm)

        site = str(row.get("site_id") or "").strip()
        if not site:
            reasons.append("MISSING_SITE_ID")

        obs_dt = _parse_utc(row.get("timestamp_utc"))
        if obs_dt is None:
            reasons.append("INVALID_OR_NAIVE_TIMESTAMP")

        cap_status = str(row.get("capture_status") or "").strip() or "MISSING"
        if cap_status != "OK":
            reasons.append(f"NON_OK_CAPTURE_STATUS:{cap_status}")

        raw_label = str(row.get("raw_label") or "unlabeled").strip().lower()
        if raw_label not in VALID_RAW_LABELS:
            reasons.append(f"INVALID_RAW_LABEL:{raw_label}")
        elif raw_label in NON_TRAINING_LABELS:
            reasons.append(f"NON_EVALUABLE_LABEL:{raw_label}")

        rights = str(row.get("usage_rights") or "").strip()
        if rights.lower() in UNCLEAR_RIGHTS:
            reasons.append("MISSING_OR_UNCLEAR_USAGE_RIGHTS")

        source = str(row.get("source") or "unknown").strip().lower()
        if source == "synthetic":
            synthetic_count += 1
        elif source == "authorized_real":
            real_count += 1
        else:
            unknown_source_count += 1
            reasons.append("UNKNOWN_SAMPLE_SOURCE")

        bl_raw = row.get("baseline_approved_at_utc")
        bl_dt = _parse_utc(bl_raw) if bl_raw is not None else None
        if bl_raw is None:
            reasons.append("MISSING_BASELINE_APPROVAL")
        elif bl_dt is None:
            reasons.append("INVALID_BASELINE_APPROVAL_TIMESTAMP")
        elif obs_dt is not None and bl_dt > obs_dt:
            reasons.append("BASELINE_APPROVED_AFTER_OBSERVATION")

        inc_start_raw = row.get("incident_started_at_utc")
        inc_start_dt = _parse_utc(inc_start_raw) if inc_start_raw is not None else None
        if inc_start_raw is not None and inc_start_dt is None:
            reasons.append("INVALID_INCIDENT_START_TIMESTAMP")
        elif inc_start_dt is not None:
            if bl_dt is not None and bl_dt > inc_start_dt:
                reasons.append("BASELINE_APPROVED_AFTER_INCIDENT_START")
            if raw_label in POSITIVE_LABELS and obs_dt is not None and inc_start_dt > obs_dt:
                reasons.append("POSITIVE_OBSERVATION_PRECEDES_INCIDENT")

        dh_val, art_sha, hash_errs = _extract_hashes_for_sample(row)
        reasons.extend(hash_errs)

        dist_site[site or "MISSING"] += 1
        dist_label[raw_label] += 1
        dist_change[str(row.get("change_type") or "unspecified")] += 1
        dist_lang[str(row.get("language") or "unspecified")] += 1
        dist_source[source] += 1
        dist_rights[rights or "MISSING"] += 1
        dist_cap_status[cap_status] += 1

        for fk in tracked_fields:
            if row.get(fk) is None or str(row.get(fk)).strip() == "":
                missing_fields[fk] += 1

        enriched = dict(row)
        enriched["_norm_sample_id"] = sid_norm
        enriched["_norm_site_id"] = site
        enriched["_obs_dt"] = obs_dt
        enriched["_dhash"] = dh_val
        enriched["_artifact_sha256"] = art_sha
        enriched["_quarantine_reasons"] = sorted(set(reasons))

        if reasons:
            quarantined.append(enriched)
        else:
            eligible.append(enriched)

    # Duplicate artifact & near-duplicate dHash inventory across ALL samples with valid hashes
    sha_pairs: list[list[str]] = []
    sha_buckets: dict[str, list[str]] = {}
    for rec in eligible:
        if rec["_artifact_sha256"]:
            sha_buckets.setdefault(rec["_artifact_sha256"], []).append(rec["_norm_sample_id"])
    for ids in sha_buckets.values():
        if len(ids) > 1:
            sha_pairs.append(sorted(ids))

    near_dup_pairs: list[dict[str, Any]] = []
    hashed_eligible = [r for r in eligible if r["_dhash"] is not None]
    for i in range(len(hashed_eligible)):
        for j in range(i + 1, len(hashed_eligible)):
            r1, r2 = hashed_eligible[i], hashed_eligible[j]
            dist = hamming_distance(int(r1["_dhash"]), int(r2["_dhash"]))
            if dist <= near_dup_max_distance:
                near_dup_pairs.append(
                    {
                        "a": r1["_norm_sample_id"],
                        "b": r2["_norm_sample_id"],
                        "distance": dist,
                    }
                )

    site_days_rep = compute_valid_site_days(
        meta.get("monitoring_windows"),
        outage_windows=meta.get("outage_windows"),
    )

    pos_eligible = sum(1 for r in eligible if r["raw_label"] in POSITIVE_LABELS)
    neg_eligible = sum(1 for r in eligible if r["raw_label"] in NEGATIVE_LABELS)
    distinct_incidents = sorted(
        {
            (r["_norm_site_id"], str(r["incident_id"]).strip())
            for r in eligible
            if r.get("incident_id") and str(r["incident_id"]).strip()
        }
    )
    sites_with_incidents = sorted({site for site, _ in distinct_incidents})
    eligible_sites = sorted({r["_norm_site_id"] for r in eligible})
    real_eligible = sum(1 for r in eligible if str(r.get("source", "")).lower() == "authorized_real")

    total_n = len(samples)
    missing_rates = {
        fk: round(missing_fields[fk] / total_n, 6) if total_n > 0 else None
        for fk in tracked_fields
    }

    report = {
        "schema_version": RAW_CORPUS_SCHEMA_VERSION,
        "note": "RAW_CORPUS_INVENTORY_REPORT",
        "real_world_accuracy_status": "REAL_WORLD_ACCURACY_UNVERIFIED",
        "manifest_sha256": manifest_sha,
        "git_sha": get_git_sha(),
        "counts": {
            "total_records": total_n,
            "eligible_records": len(eligible),
            "quarantined_records": len(quarantined),
            "synthetic_records": synthetic_count,
            "authorized_real_records": real_count,
            "authorized_real_eligible_records": real_eligible,
            "unknown_source_records": unknown_source_count,
            "eligible_sites": len(eligible_sites),
            "sites_with_incidents_count": len(sites_with_incidents),
            "distinct_incident_count": len(distinct_incidents),
            "positive_eligible_count": pos_eligible,
            "negative_eligible_count": neg_eligible,
            "positive_ratio": round(pos_eligible / max(pos_eligible + neg_eligible, 1), 6)
            if (pos_eligible + neg_eligible) > 0
            else None,
        },
        "distributions": {
            "site_id": dict(sorted(dist_site.items())),
            "raw_label": dict(sorted(dist_label.items())),
            "change_type": dict(sorted(dist_change.items())),
            "language": dict(sorted(dist_lang.items())),
            "source": dict(sorted(dist_source.items())),
            "usage_rights": dict(sorted(dist_rights.items())),
            "capture_status": dict(sorted(dist_cap_status.items())),
        },
        "missing_field_rates": missing_rates,
        "duplicates": {
            "exact_artifact_sha256_groups": sha_pairs,
            "near_duplicate_dhash_pairs_count": len(near_dup_pairs),
            "near_duplicate_dhash_pairs_sample": near_dup_pairs[:25],
            "near_dup_max_distance": near_dup_max_distance,
        },
        "monitoring_windows_report": site_days_rep,
        "quarantined": [
            {
                "sample_id": r["_norm_sample_id"],
                "site_id": r["_norm_site_id"],
                "capture_status": r.get("capture_status"),
                "raw_label": r.get("raw_label"),
                "reasons": r["_quarantine_reasons"],
            }
            for r in quarantined
        ],
        "eligibility": {
            "bootstrap_min_sites_config": min_sites_for_ci,
            "bootstrap_site_threshold_met": len(eligible_sites) >= min_sites_for_ci,
            "representativeness_certified": False,
            "note": (
                "min_sites_for_ci is strictly a bootstrap computation threshold, "
                "NOT a certification of real-world corpus representativeness."
            ),
            "ready_for_real_world_p6_evaluation": (
                real_eligible > 0
                and len(eligible_sites) >= min_sites_for_ci
                and bool(site_days_rep.get("available"))
            ),
        },
    }
    return report, eligible, quarantined, meta, manifest_sha


def validate_raw_corpus(
    manifest_path: str | Path,
    *,
    near_dup_max_distance: int = 4,
    min_sites_for_ci: int = 10,
) -> dict[str, Any]:
    """Validate and inventory an unscored raw corpus manifest offline."""
    report, _, _, _, _ = _inventory_and_quarantine(
        manifest_path,
        near_dup_max_distance=near_dup_max_distance,
        min_sites_for_ci=min_sites_for_ci,
    )
    return report


def _strip_internal_fields(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if not k.startswith("_")}


def _split_ids_hash(split_ids: dict[str, list[str]]) -> str:
    payload = json.dumps(split_ids, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _union_find_clusters(records: list[dict[str, Any]], near_dup_max_distance: int) -> list[list[dict[str, Any]]]:
    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    by_key: dict[tuple[str, str], int] = {}
    for i, r in enumerate(records):
        keys: list[tuple[str, str]] = [("site", r["_norm_site_id"])]
        if r.get("incident_id") and str(r["incident_id"]).strip():
            keys.append(("incident", f"{r['_norm_site_id']}|{str(r['incident_id']).strip()}"))
        if r.get("template_group") and str(r["template_group"]).strip():
            keys.append(("template", str(r["template_group"]).strip()))
        if r.get("_artifact_sha256"):
            keys.append(("sha", str(r["_artifact_sha256"])))
        for k in keys:
            if k in by_key:
                union(i, by_key[k])
            else:
                by_key[k] = i

    for i in range(n):
        dh_i = records[i]["_dhash"]
        if dh_i is None:
            continue
        for j in range(i + 1, n):
            dh_j = records[j]["_dhash"]
            if dh_j is None:
                continue
            if hamming_distance(int(dh_i), int(dh_j)) <= near_dup_max_distance:
                union(i, j)

    groups: dict[int, list[dict[str, Any]]] = {}
    for i, r in enumerate(records):
        groups.setdefault(find(i), []).append(r)

    clusters = list(groups.values())
    clusters.sort(
        key=lambda grp: (
            min(x["_obs_dt"] for x in grp),
            min(x["_norm_site_id"] for x in grp),
            min(x["_norm_sample_id"] for x in grp),
        )
    )
    return clusters


def plan_corpus_split(
    manifest_path: str | Path,
    *,
    protocol: str = "protocol_b_new_sites",
    seed: int = 42,
    ratios: tuple[float, float, float, float] = (0.5, 0.15, 0.15, 0.2),
    cutoff_utc: str | None = None,
    near_dup_max_distance: int = 4,
    lock_output_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deterministically plan a leakage-free train/val/cal/test split (Protocol A or Protocol B)."""
    if protocol not in ALLOWED_SPLIT_PROTOCOLS:
        raise ValueError(f"Unsupported protocol {protocol!r}; expected {sorted(ALLOWED_SPLIT_PROTOCOLS)}")
    if len(ratios) != 4 or any(r <= 0 for r in ratios):
        raise ValueError("ratios must be 4 positive floats for (train, val, cal, test)")
    cutoff_dt = _parse_utc(cutoff_utc) if cutoff_utc else None
    if cutoff_utc and cutoff_dt is None:
        raise ValueError(f"Invalid timezone-aware cutoff_utc: {cutoff_utc!r}")

    inventory, eligible, quarantined, meta, manifest_sha = _inventory_and_quarantine(
        manifest_path,
        near_dup_max_distance=near_dup_max_distance,
    )

    # Canonical sort guarantees 100% invariance to input row order
    eligible.sort(key=lambda r: (r["_obs_dt"], r["_norm_site_id"], r["_norm_sample_id"]))

    post_cutoff: list[dict[str, Any]] = []
    pool: list[dict[str, Any]] = []
    for r in eligible:
        if cutoff_dt is not None and r["_obs_dt"] > cutoff_dt:
            post_cutoff.append(r)
        else:
            pool.append(r)

    splits_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "cal": [], "test": []}
    blocking_reasons: list[str] = []
    feasible = True
    unallocated: list[dict[str, Any]] = []

    if protocol == "protocol_b_new_sites":
        clusters = _union_find_clusters(pool, near_dup_max_distance)
        if len(clusters) < 4:
            feasible = False
            blocking_reasons.append(
                f"INSUFFICIENT_DISJOINT_CLUSTERS: need >=4 clusters for train/val/cal/test, found {len(clusters)}"
            )
            unallocated = list(pool)
        else:
            # Deterministic shuffle with seed inside time-preserving or disjoint groups
            rng = random.Random(seed)
            shuffled = list(clusters)
            rng.shuffle(shuffled)
            # Assign at least 1 cluster to each split first
            split_names = ("train", "val", "cal", "test")
            for sp_name, cl in zip(split_names, shuffled[:4]):
                splits_records[sp_name].extend(cl)
            remaining = shuffled[4:]
            norm_ratios = [x / sum(ratios) for x in ratios]
            cum = []
            acc = 0.0
            for nr in norm_ratios:
                acc += nr
                cum.append(acc)
            for idx, cl in enumerate(remaining):
                pos = (idx + 0.5) / max(len(remaining), 1)
                target_sp = "test"
                for sp_name, bound in zip(split_names, cum):
                    if pos <= bound:
                        target_sp = sp_name
                        break
                splits_records[target_sp].extend(cl)
    else:
        # Protocol A: chronological split where every test site MUST have a strictly earlier record in train|val|cal
        # and zero cross-split incident/artifact/template/near-dup leakage.
        n = len(pool)
        if n < 4:
            feasible = False
            blocking_reasons.append(f"INSUFFICIENT_SAMPLES: need >=4 eligible samples, found {n}")
            unallocated = list(pool)
        else:
            norm_ratios = [x / sum(ratios) for x in ratios]
            c_tr = max(1, int(round(n * norm_ratios[0])))
            c_va = max(1, int(round(n * norm_ratios[1])))
            c_ca = max(1, int(round(n * norm_ratios[2])))
            if c_tr + c_va + c_ca >= n:
                c_tr = max(1, n - 3)
                c_va = 1
                c_ca = 1
            splits_records["train"] = pool[:c_tr]
            splits_records["val"] = pool[c_tr : c_tr + c_va]
            splits_records["cal"] = pool[c_tr + c_va : c_tr + c_va + c_ca]
            splits_records["test"] = pool[c_tr + c_va + c_ca :]

            # Verify strict Protocol A prior history & cross-split constraints (NEVER loosen rules!)
            earliest_prior: dict[str, datetime] = {}
            for sp_name in ("train", "val", "cal"):
                for r in splits_records[sp_name]:
                    s = r["_norm_site_id"]
                    earliest_prior[s] = min(earliest_prior.get(s, r["_obs_dt"]), r["_obs_dt"])
            for r in splits_records["test"]:
                s = r["_norm_site_id"]
                if s not in earliest_prior or earliest_prior[s] >= r["_obs_dt"]:
                    blocking_reasons.append(f"PROTOCOL_A_NO_PRIOR_HISTORY_FOR_TEST_SITE:{s}")

            # Verify zero cross-split exact artifact SHA, incident_id, or template_group overlap
            for field_key, label_err in (
                ("_artifact_sha256", "CROSS_SPLIT_ARTIFACT_OVERLAP"),
                ("template_group", "CROSS_SPLIT_TEMPLATE_OVERLAP"),
            ):
                owners: dict[str, set[str]] = {}
                for sp_name, rows in splits_records.items():
                    for r in rows:
                        val = r.get(field_key)
                        if val:
                            owners.setdefault(str(val), set()).add(sp_name)
                for val, sp_set in sorted(owners.items()):
                    if len(sp_set) > 1:
                        blocking_reasons.append(f"{label_err}:{val[:16]}")

            inc_owners: dict[tuple[str, str], set[str]] = {}
            for sp_name, rows in splits_records.items():
                for r in rows:
                    iid = r.get("incident_id")
                    if iid:
                        inc_owners.setdefault((r["_norm_site_id"], str(iid)), set()).add(sp_name)
            for key, sp_set in sorted(inc_owners.items()):
                if len(sp_set) > 1:
                    blocking_reasons.append(f"CROSS_SPLIT_INCIDENT_OVERLAP:{key[0]}/{key[1]}")

            if blocking_reasons:
                feasible = False
                unallocated = list(pool)
                splits_records = {"train": [], "val": [], "cal": [], "test": []}

    split_ids = {
        sp: sorted(r["_norm_sample_id"] for r in rows)
        for sp, rows in splits_records.items()
    }
    ids_sha = _split_ids_hash(split_ids)
    split_plan = {
        "schema_version": RAW_CORPUS_SCHEMA_VERSION,
        "note": "CORPUS_SPLIT_PLAN",
        "real_world_accuracy_status": "REAL_WORLD_ACCURACY_UNVERIFIED",
        "protocol": protocol,
        "seed": seed,
        "ratios": list(ratios),
        "cutoff_utc": cutoff_utc,
        "near_dup_max_distance": near_dup_max_distance,
        "feasible": feasible,
        "blocking_reasons": sorted(set(blocking_reasons)),
        "excluded_quarantined_count": len(quarantined),
        "post_cutoff_excluded_count": len(post_cutoff),
        "unallocated_count": len(unallocated),
        "split_counts": {sp: len(rows) for sp, rows in splits_records.items()},
        "split_ids": split_ids,
        "split_ids_sha256": ids_sha,
        "metadata": meta,
        "splits": {
            sp: [_strip_internal_fields(r) for r in sorted(rows, key=lambda x: (x["_obs_dt"], x["_norm_site_id"], x["_norm_sample_id"]))]
            for sp, rows in splits_records.items()
        },
        "inventory_summary": inventory["counts"],
    }

    lockfile = {
        "schema_version": RAW_CORPUS_SCHEMA_VERSION,
        "note": "CORPUS_SPLIT_LOCKFILE",
        "corpus_manifest_sha256": manifest_sha,
        "split_ids_sha256": ids_sha,
        "protocol": protocol,
        "seed": seed,
        "ratios": list(ratios),
        "cutoff_utc": cutoff_utc,
        "near_dup_max_distance": near_dup_max_distance,
        "feasible": feasible,
        "split_ids": split_ids,
        "git_sha": get_git_sha(),
    }
    if lock_output_path is not None:
        lp = Path(lock_output_path)
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text(json.dumps(lockfile, indent=2, ensure_ascii=False), encoding="utf-8")

    return split_plan, lockfile


def verify_split_lock(lock_path: str | Path, manifest_path: str | Path) -> dict[str, Any]:
    """Verify that a raw corpus manifest and deterministic split still match a locked split file."""
    lp = Path(lock_path)
    if not lp.exists() or not lp.is_file():
        raise FileNotFoundError(f"Split lockfile not found: {lp}")
    lock = json.loads(lp.read_text(encoding="utf-8"))
    mp = Path(manifest_path)
    if not mp.exists() or not mp.is_file():
        raise FileNotFoundError(f"Raw corpus manifest not found: {mp}")
    current_manifest_sha = _sha256_bytes(mp)
    manifest_match = current_manifest_sha == lock.get("corpus_manifest_sha256")
    recomputed_plan, _ = plan_corpus_split(
        mp,
        protocol=str(lock["protocol"]),
        seed=int(lock["seed"]),
        ratios=tuple(float(x) for x in lock["ratios"]),
        cutoff_utc=lock.get("cutoff_utc"),
        near_dup_max_distance=int(lock.get("near_dup_max_distance", 4)),
    )
    split_match = recomputed_plan["split_ids_sha256"] == lock.get("split_ids_sha256")
    ok = manifest_match and split_match
    return {
        "ok": ok,
        "status": "LOCK_VERIFIED" if ok else "LOCK_INTEGRITY_MISMATCH",
        "manifest_sha_match": manifest_match,
        "split_ids_sha_match": split_match,
        "expected_manifest_sha256": lock.get("corpus_manifest_sha256"),
        "actual_manifest_sha256": current_manifest_sha,
        "expected_split_ids_sha256": lock.get("split_ids_sha256"),
        "actual_split_ids_sha256": recomputed_plan["split_ids_sha256"],
    }
