"""Evaluation contracts for the b451ca7 public API. No network or model weights."""

import json
from copy import deepcopy

import numpy as np
import pytest

from web_deface_detect.calibration import SplitConformalClassifier
from web_deface_detect.eval_harness import evaluate_dataset, validate_no_split_leakage


def fixture():
    data = {}
    for day, split in enumerate(("train", "val", "test"), 1):
        data[split] = [
            dict(
                sample_id=f"{split}-{i}",
                site_id=f"site-{split}",
                timestamp_utc=f"2026-01-{day:02d}T00:{i:02d}:00Z",
                dhash=f"{(day * 2 + i) * 0x1111111111111111:016x}",
                label=i,
                baseline_score=float(i),
                ml_logits=[3.0, 0.0] if i == 0 else [0.0, 3.0],
            )
            for i in range(2)
        ]
    return data


def run(tmp_path, rows, weight=0.5):
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    return evaluate_dataset(path, hybrid_ml_weight=weight)


def test_control_valid_splits():
    assert validate_no_split_leakage(fixture())["site_disjoint"] is True


def test_control_repeated_site_rejected():
    rows = fixture()
    rows["test"][0]["site_id"] = rows["train"][0]["site_id"]
    with pytest.raises(ValueError):
        validate_no_split_leakage(rows)


@pytest.mark.parametrize(
    "key,bad,claim",
    [
        ("site_id", None, "site_disjoint"),
        ("timestamp_utc", "not-a-date", "temporal_ordered"),
        ("dhash", None, "near_duplicate_checked"),
    ],
)
def test_missing_data_cannot_certify_split(key, bad, claim):
    rows = fixture()
    rows["test"][0][key] = bad
    try:
        status = validate_no_split_leakage(rows)
    except ValueError:
        return
    if key == "dhash":
        assert status.get(claim) is False or status.get("near_duplicate_status") in (
            "INCOMPLETE",
            "UNVERIFIED",
            "NOT_EVALUABLE",
        ), status
    else:
        assert status.get(claim) is not True, status


@pytest.mark.parametrize(
    "key,value",
    [
        ("label", 2),
        ("label", 0.5),
        ("baseline_score", float("nan")),
        ("baseline_score", 1.5),
        ("baseline_score", None),
    ],
)
def test_invalid_binary_benchmark_must_not_succeed(tmp_path, key, value):
    rows = fixture()
    for part in rows.values():
        for row in part:
            row.pop("ml_logits")
    if value is None:
        rows["test"][0].pop(key)
    else:
        rows["test"][0][key] = value
    try:
        report = run(tmp_path, rows)
    except ValueError:
        return
    assert report["modes"].get("baseline_only", {}).get("f1") is None


@pytest.mark.parametrize("n,special", [(18, True), (19, False), (20, False), (39, False)])
def test_quantile_boundary(n, special):
    # At alpha 0.05 the corrected ranks are 19, 19, 20 and 38.
    # Every true-class score equals 0.2, including the maximum.
    rows = np.tile([0.8, 0.2], (n, 1))
    estimator = SplitConformalClassifier(alpha=0.05)
    q = estimator.fit(rows, np.zeros(n, dtype=int))
    assert q == pytest.approx(1.0 if special else 0.2)
    assert estimator.predict_set([0.8, 0.2]) == ([0, 1] if special else [0])


def test_zero_ml_weight_is_invariant_to_ml_only_changes(tmp_path):
    a = fixture()
    b = deepcopy(a)
    for row in b["test"]:
        row["ml_logits"].reverse()
    x = run(tmp_path, a, 0.0)["modes"]["hybrid"]
    y = run(tmp_path, b, 0.0)["modes"]["hybrid"]
    for key in ("precision", "recall", "f1", "ece", "conformal_coverage", "conformal_abstain_rate"):
        assert x.get(key) == y.get(key), (key, x.get(key), y.get(key))


def test_existing_demo_directory_is_preserved(tmp_path, monkeypatch):
    from web_deface_detect import cli, demo

    def stop(*args, **kwargs):
        pytest.fail("Existing directory must be rejected before entering the demo")

    monkeypatch.setattr(demo, "FixtureEnvironment", stop)
    monkeypatch.setattr("shutil.rmtree", stop)
    marker = tmp_path / "operator.txt"
    marker.write_text("keep me", encoding="utf-8")
    assert cli.main(["demo", "--output-dir", str(tmp_path)]) == cli.EXIT_CONFIG_ERROR
    assert marker.read_text(encoding="utf-8") == "keep me"


def test_five_unmapped_logits_not_silently_used_as_binary(tmp_path):
    rows = fixture()
    for part in rows.values():
        for row in part:
            row["ml_logits"] += [10.0, 0.0, 0.0]
    try:
        report = run(tmp_path, rows)
    except ValueError:
        return
    assert "ml_only" not in report["modes"] and "hybrid" not in report["modes"]


def test_cal_split_drives_quantile_and_not_temperature(tmp_path):
    a = fixture()
    for r in a["test"]:
        r["timestamp_utc"] = "2026-01-04T00:00:00Z"
    a["cal"] = [
        dict(
            sample_id=f"cal-{i}",
            site_id="site-cal",
            timestamp_utc="2026-01-03T00:00:00Z",
            label=i % 2,
            dhash=f"{0xABCD1234DEAD0000 + i:016x}",
            ml_logits=[3, 0] if i % 2 == 0 else [0, 3],
        )
        for i in range(20)
    ]
    b = deepcopy(a)
    for row in b["cal"]:
        row["ml_logits"].reverse()
    first, second = (run(tmp_path, rows)["calibration"] for rows in (a, b))
    assert first["temperature"] == second["temperature"]
    assert first["conformal_qhat"] < second["conformal_qhat"]


def test_cal_split_overlap_is_blocked():
    rows = fixture()
    rows["cal"] = [dict(rows["val"][0], sample_id="independent-id")]
    with pytest.raises(ValueError):
        validate_no_split_leakage(rows)
