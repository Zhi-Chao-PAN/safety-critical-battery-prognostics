"""Exercise the independent reader on tiny, hand-calculated two-cell tables."""

import csv
import json
import math
import subprocess
import sys
from itertools import product

import pytest

from src.stress_audit import MANIFEST, audit, compare


def write_run(path, shift=0.0):
    path.mkdir()
    spec = {
        "schema": "stress-suite/v1",
        "training_seed": 42,
        "severity": 0.5,
        "seeds": [12, 34],
        "corruptions": ["gaussian"],
        "target_cells": ["A", "B"],
        "cells": {cell: {"cycles": 5, "trajectory_sha256": cell.lower() * 64} for cell in ("A", "B")},
    }
    (path / MANIFEST).write_text(json.dumps(spec), encoding="utf-8")
    (path / "SUCCESS").touch()
    details = [["protocol", "cell_id", "seed", "corruption", "model", "rmse", "violation_rate", "violation_count"]]
    means = [["protocol", "seed", "corruption", "model", "rmse", "violation_rate"]]
    summary = [
        ["protocol", "corruption", "model", "rmse_mean", "rmse_std", "violation_rate_mean", "violation_rate_std"]
    ]
    for protocol, model in product(("same_cell", "logo"), ("pinn", "lstm")):
        tag = ["gaussian", model]
        opposite = -shift if protocol == "logo" else shift
        for seed, value in [(12, 1), (34, 3)]:
            details.append([protocol, "A", seed, *tag, value + shift, 25, 1])
            details.append([protocol, "B", seed, *tag, value + opposite, 0, 0])
            means.append([protocol, seed, *tag, value + (shift + opposite) / 2, 12.5])
        summary.append([protocol, *tag, 2 + (shift + opposite) / 2, math.sqrt(2), 12.5, 0])
    for name, rows in [("details", details), ("seed_summary", means), ("summary", summary)]:
        file = path / f"real_data_stress_suite_{name}.csv"
        with file.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(rows[0])
            writer.writerows(reversed(rows[1:]) if shift else rows[1:])
    return path


def run_cli(*paths):
    return subprocess.run(
        [sys.executable, "-S", "-m", "src.stress_audit", "--json", *paths],
        capture_output=True,
        text=True,
        timeout=15,
    )


def test_bundled_snapshot_audits_without_external_packages():
    result = run_cli()
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)["baseline"]
    assert report["status"] == "SNAPSHOT"
    assert (report["detail_rows"], report["seed_rows"], report["summary_rows"]) == (480, 80, 16)


def test_compare_pairs_by_key_and_expose_changes_hidden_by_means(tmp_path):
    left, right = write_run(tmp_path / "a"), write_run(tmp_path / "b", 0.25)
    result = run_cli(left, right)
    assert result.returncode == 0, result.stderr
    changes = json.loads(result.stdout)["changes"]
    assert len(changes) == 4
    for row in changes:
        assert row["pairs"] == 4
        assert row["delta_rmse_ah"] == (0.0 if row["protocol"] == "logo" else 0.25)
        assert row["delta_violation_pp"] == 0
        assert row["largest_absolute_change"] == {"cell": "A", "seed": 12, "delta_rmse_ah": 0.25}


@pytest.mark.parametrize(
    ("table", "which", "replacement", "message"),
    [
        ("details", "rmse", "nan", "invalid rmse"),
        ("details", "violation_count", "0", "violation_rate"),
        ("details", "cell_id", "X", "missing"),
        ("details", "seed", "34", "duplicate"),
        ("seed_summary", "rmse", "12", "rmse expected"),
        ("summary", "rmse_std", "1.0", "rmse_std expected"),
        ("summary", "violation_rate_mean", "50", "violation_rate_mean expected"),
    ],
)
def test_detects_invalid_rows_and_both_aggregation_errors(tmp_path, table, which, replacement, message):
    path = write_run(tmp_path / "run")
    file = path / f"real_data_stress_suite_{table}.csv"
    rows = file.read_text().splitlines()
    row = rows[1].split(",")
    row[rows[0].split(",").index(which)] = replacement
    rows[1] = ",".join(row)
    file.write_text("\n".join(rows))
    with pytest.raises(ValueError, match=message):
        audit(path)


@pytest.mark.parametrize("key", ["training_seed", "severity", "cells"])
def test_comparison_refuses_to_pool_different_designs(tmp_path, key):
    left, right = write_run(tmp_path / "a"), write_run(tmp_path / "b")
    manifest = right / MANIFEST
    data = json.loads(manifest.read_text())
    if key == "cells":
        data["cells"]["A"]["trajectory_sha256"] = "9" * 64
    else:
        data[key] += 1
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=f"incompatible manifests: {key}"):
        compare(audit(left), audit(right))


@pytest.mark.parametrize("marker", ["RUNNING", "FAILED", "SKIPPED", "PARTIAL"])
def test_cli_refuses_ambiguous_or_incomplete_outcomes(tmp_path, marker):
    path = write_run(tmp_path / "run")
    if marker != "RUNNING":
        (path / "SUCCESS").unlink()
    (path / marker).touch()
    result = run_cli(path)
    assert result.returncode == 1
    assert result.stdout == ""
    assert marker in result.stderr and "Traceback" not in result.stderr


def test_missing_whole_seed_is_not_treated_as_a_smaller_experiment(tmp_path):
    path = write_run(tmp_path / "run")
    for table in ("details", "seed_summary"):
        file = path / f"real_data_stress_suite_{table}.csv"
        lines = file.read_text().splitlines()
        file.write_text("\n".join(line for line in lines if ",34," not in line))
    with pytest.raises(ValueError, match="expected 16 rows, found 8"):
        audit(path)


def test_ambiguous_manifest_is_rejected(tmp_path):
    path = write_run(tmp_path / "run")
    file = path / MANIFEST
    file.write_text('{"severity":0.2,' + file.read_text()[1:])
    with pytest.raises(ValueError, match="duplicate manifest field severity"):
        audit(path)
