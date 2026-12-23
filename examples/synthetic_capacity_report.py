"""Write a CPU-only report for a three-cycle synthetic capacity trajectory."""

import argparse
import json
import logging
import sys
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.real_data_validation import InvalidCapacityPredictionError, evaluate_models_on_signals
from src.evaluation.validation_run import ReportStatus, run_validation


class ConstantBaseline:
    capacity_ah = 1.5

    def __init__(self, inject_nan: bool):
        self.inject_nan = inject_nan

    def predict(self, features: np.ndarray, **kwargs) -> np.ndarray:
        mean = np.full(len(features), self.capacity_ah)
        if self.inject_nan:
            mean[1] = np.nan
        return mean


def write_report(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def evaluate(directory: Path, *, inject_nan: bool) -> ReportStatus:
    truth = np.full(3, 2.0)
    baseline = ConstantBaseline(inject_nan)
    inputs = {
        "source": "synthetic",
        "cell": "SYNTH_01",
        "model": "constant",
        "reference_capacity_ah": truth.tolist(),
        "baseline_capacity_ah": baseline.capacity_ah,
        "injected_nan_index": 1 if inject_nan else None,
    }
    try:
        result = evaluate_models_on_signals(
            {"constant": baseline}, "SYNTH_01", np.arange(1, len(truth) + 1), truth, {"clean": truth}
        )
    except InvalidCapacityPredictionError as exc:
        write_report(directory / "failure.json", {**inputs, "status": "FAILED", "error": str(exc)})
        raise

    metrics = result.evaluations["constant"]["clean"]
    write_report(
        directory / "report.json",
        {
            **inputs,
            "status": "SUCCESS",
            "rmse_ah": metrics.rmse,
            "upward_steps": metrics.violation_count,
            "adjacent_pairs": result.n_cycles - 1,
            "violation_rate_percent": metrics.violation_rate,
        },
    )
    return "SUCCESS"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inject-nan", action="store_true", help="Replace the second prediction with NaN.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        run_validation("synthetic", partial(evaluate, inject_nan=args.inject_nan))
    except InvalidCapacityPredictionError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
