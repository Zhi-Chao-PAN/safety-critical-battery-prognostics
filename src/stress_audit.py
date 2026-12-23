"""Recompute stress-suite tables and compare matched runs with the Python standard library."""

import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

MANIFEST = "stress_suite_manifest.json"
PROTOCOLS = ("same_cell", "logo")
MODELS = ("pinn", "lstm")
CORRUPTIONS = ("gaussian", "bias_drift", "impulse_spikes", "missing_segments")
GROUP = ("protocol", "corruption", "model")
METRICS = ("rmse", "violation_rate")
SUMMARY = tuple(f"{metric}_{stat}" for metric in METRICS for stat in ("mean", "std"))
MARKERS = {"SUCCESS", "PARTIAL", "FAILED", "RUNNING", "SKIPPED"}


def _seed(value) -> bool:
    return type(value) is int and 0 <= value < 2**32


def validate_manifest(spec: dict, status: str) -> None:
    """v1 fixes two protocols and two models. Validate all remaining experimental axes."""
    if not isinstance(spec, dict) or spec.get("schema") != "stress-suite/v1":
        raise ValueError("unknown stress suite manifest schema")
    severity = spec.get("severity")
    if type(severity) not in (float, int) or not math.isfinite(severity) or severity < 0:
        raise ValueError("invalid severity")
    if not _seed(spec.get("training_seed")):
        raise ValueError("invalid training_seed")
    for key, valid in (
        ("seeds", _seed),
        ("corruptions", lambda item: item in CORRUPTIONS),
        ("target_cells", lambda item: isinstance(item, str) and re.fullmatch(r"[\w.-]+", item)),
    ):
        items = spec.get(key)
        if not isinstance(items, list) or not items or not all(map(valid, items)) or len(set(items)) != len(items):
            raise ValueError(f"invalid or duplicate {key}")
    cells = spec.get("cells")
    targets = set(spec["target_cells"])
    if not isinstance(cells, dict) or len(cells) < 2 or not cells.keys() <= targets:
        raise ValueError("expected at least two evaluated target cells")
    if (cells.keys() == targets) != (status == "SUCCESS"):
        raise ValueError(f"cell coverage contradicts {status} marker")
    for cell, info in cells.items():
        if not isinstance(info, dict) or type(info.get("cycles")) is not int or info["cycles"] < 2:
            raise ValueError(f"invalid cycle count for {cell}")
        digest = info.get("trajectory_sha256")
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"invalid trajectory digest for {cell}")


def _table(directory: Path, table: str, axes: tuple, measures: tuple) -> dict:
    file = directory / f"real_data_stress_suite_{table}.csv"
    columns = (*GROUP, *axes, *measures)
    result = {}
    with file.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if sorted(reader.fieldnames or []) != sorted(columns):
            raise ValueError(f"{file.name}: missing, duplicate or unexpected columns")
        for row in reader:
            location = f"{file.name}:{reader.line_num}"
            if None in row or any(not value for value in row.values()):
                raise ValueError(f"{location}: malformed row")
            key = tuple(row[name] for name in (*GROUP, *axes))
            if key in result:
                raise ValueError(f"{location}: duplicate {key}")
            values = {}
            for name in measures:
                try:
                    value = int(row[name]) if name == "violation_count" else float(row[name])
                except ValueError as exc:
                    raise ValueError(f"{location}: invalid {name}") from exc
                if not math.isfinite(value) or value < 0 or (name.startswith("violation_rate") and value > 100):
                    raise ValueError(f"{location}: invalid {name}")
                values[name] = value
            result[key] = values
    return result


def _check(table: str, key: tuple, actual: dict, expected: dict) -> None:
    if key not in actual:
        raise ValueError(f"{table}: missing {key}")
    for name, value in expected.items():
        observed = actual[key][name]
        if not math.isclose(observed, value, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"{table}: {key} {name} expected {value}, found {observed}")


@dataclass
class Audit:
    status: str
    spec: dict
    details: dict
    summary: dict

    def describe(self) -> dict:
        return {
            "status": self.status,
            "design": self.spec,
            "detail_rows": len(self.details),
            "seed_rows": len(self.summary) * len(self.spec["seeds"]),
            "summary_rows": len(self.summary),
        }


def check_tables(directory: Path, spec: dict, status: str) -> Audit:
    """Audit the full Cartesian product and independently reconstruct both averaging stages."""
    if status != "SNAPSHOT":
        validate_manifest(spec, status)
    details = _table(directory, "details", ("seed", "cell_id"), (*METRICS, "violation_count"))
    means = _table(directory, "seed_summary", ("seed",), METRICS)
    summary = _table(directory, "summary", (), SUMMARY)
    cells = spec["cells"]
    groups = list(product(PROTOCOLS, spec["corruptions"], MODELS))
    n_seeds = len(groups) * len(spec["seeds"])
    for name, rows, expected in (
        ("details", details, n_seeds * len(cells)),
        ("seed_summary", means, n_seeds),
        ("summary", summary, len(groups)),
    ):
        if len(rows) != expected:
            raise ValueError(f"{name}: expected {expected} rows, found {len(rows)}")
    recomputed = {}
    for group in groups:
        samples = defaultdict(list)
        for seed in spec["seeds"]:
            fold = (*group, str(seed))
            rows = []
            for cell, info in cells.items():
                key = (*fold, cell)
                if key not in details:
                    raise ValueError(f"details: missing {key}")
                row = details[key]
                count = row["violation_count"]
                if info is not None:
                    pairs = info["cycles"] - 1
                    if count > pairs:
                        raise ValueError(f"details: excessive violation_count for {key}")
                    _check("details", key, details, {"violation_rate": count / pairs * 100})
                elif bool(count) != bool(row["violation_rate"]):
                    raise ValueError(f"details: inconsistent violation_count for {key}")
                rows.append(row)
            expected_means = {metric: statistics.fmean(row[metric] for row in rows) for metric in METRICS}
            _check("seed_summary", fold, means, expected_means)
            for metric, value in expected_means.items():
                samples[metric].append(value)
        stats = {}
        for metric, values in samples.items():
            stats[f"{metric}_mean"] = statistics.fmean(values)
            stats[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        _check("summary", group, summary, stats)
        recomputed[group] = stats
    return Audit(status, spec, details, recomputed)


def _unique_fields(pairs: list[tuple]) -> dict:
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate manifest field {name}")
        result[name] = value
    return result


def audit(directory: Path | None = None) -> Audit:
    if directory is None:
        # The bundled historical tables predate run manifests. Keep their design fixed.
        return check_tables(
            Path(__file__).resolve().parents[1] / "robustness_results",
            {
                "cells": dict.fromkeys(f"CS2_{i}" for i in range(33, 39)),
                "seeds": [42, 123, 456, 789, 1024],
                "corruptions": CORRUPTIONS,
            },
            "SNAPSHOT",
        )
    markers = sorted(path.name for path in directory.iterdir() if path.name in MARKERS)
    if markers not in (["SUCCESS"], ["PARTIAL"]) or not (directory / markers[0]).is_file():
        raise ValueError(f"expected one SUCCESS or PARTIAL marker, found {markers}")
    spec = json.loads((directory / MANIFEST).read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
    return check_tables(directory, spec, markers[0])


def compare(before: Audit, after: Audit) -> list[dict]:
    if before.status != "SUCCESS" or after.status != "SUCCESS":
        raise ValueError("comparison requires two SUCCESS runs")
    if before.spec != after.spec:
        keys = sorted(k for k in before.spec.keys() | after.spec.keys() if before.spec.get(k) != after.spec.get(k))
        raise ValueError(f"incompatible manifests: {', '.join(keys)}")
    # Opposite changes on two cells can cancel in the reported group mean.
    deltas = defaultdict(dict)
    for key in sorted(before.details):
        group, seed, cell = key[:3], int(key[3]), key[4]
        deltas[group][cell, seed] = after.details[key]["rmse"] - before.details[key]["rmse"]
    changes = []
    for group in sorted(before.summary):
        old, new = before.summary[group], after.summary[group]
        pairs = deltas[group]
        peak = max(pairs, key=lambda pair: abs(pairs[pair]))
        changes.append(
            {
                **dict(zip(GROUP, group, strict=True)),
                "pairs": len(pairs),
                "largest_absolute_change": {"cell": peak[0], "seed": peak[1], "delta_rmse_ah": pairs[peak]},
                "rmse_before_ah": old["rmse_mean"],
                "rmse_after_ah": new["rmse_mean"],
                "delta_rmse_ah": new["rmse_mean"] - old["rmse_mean"],
                "delta_violation_pp": new["violation_rate_mean"] - old["violation_rate_mean"],
            }
        )
    return changes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, help="Inspect a run directory. Defaults to the bundled snapshot.")
    parser.add_argument("candidate", nargs="?", type=Path, help="Compare this second complete run against the first.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable results.")
    args = parser.parse_args()
    try:
        baseline = audit(args.run)
        result = {"baseline": baseline.describe()}
        if args.candidate:
            candidate = audit(args.candidate)
            result["candidate"] = candidate.describe()
            result["changes"] = compare(baseline, candidate)
    except (ValueError, OSError, OverflowError, csv.Error) as exc:
        parser.exit(1, f"Audit failed: {exc}\n")

    if args.json:
        print(json.dumps(result, allow_nan=False, indent=2))
        return
    for label in ("baseline", "candidate"):
        if label in result:
            run = result[label]
            print(
                f"{label} {run['status']} | {run['detail_rows']} details | {run['seed_rows']} seed means "
                f"| {run['summary_rows']} summaries verified"
            )
    if "changes" in result:
        print("candidate minus baseline                        RMSE (Ah)     upward steps (pp)   largest |ΔRMSE|")
        for row in result["changes"]:
            peak = row["largest_absolute_change"]
            print(
                f"{row['protocol']:12} {row['corruption']:18} {row['model']:6} "
                f"{row['delta_rmse_ah']:+17.8f} {row['delta_violation_pp']:+21.8f}   "
                f"{peak['delta_rmse_ah']:+.8f} Ah ({peak['cell']}, seed {peak['seed']})"
            )


if __name__ == "__main__":
    main()
