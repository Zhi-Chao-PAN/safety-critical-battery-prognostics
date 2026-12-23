import importlib.util
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.real_data_validation import (
    CellResult,
    InvalidCapacityPredictionError,
    ModelMetrics,
    evaluate_models_on_cell,
)

ROOT = Path(__file__).parent.parent.parent


def load_script_module(script_name: str):
    script_path = ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def build_dummy_result(
    cell_id: str, cycles: np.ndarray, capacity: np.ndarray, noisy_capacity: np.ndarray
) -> CellResult:
    metrics = ModelMetrics(
        rmse=0.0,
        violation_rate=0.0,
        violation_count=0,
        predictions=capacity.copy(),
    )
    return CellResult(
        cell_id=cell_id,
        n_cycles=len(cycles),
        cycles=cycles,
        ground_truth=capacity,
        noisy_capacity=noisy_capacity,
        evaluations={
            "pinn": {"clean": metrics, "noisy": metrics},
            "lstm": {"clean": metrics, "noisy": metrics},
        },
    )


def test_logo_fold_keeps_train_and_test_cells_disjoint(monkeypatch):
    module = load_script_module("validate_real_data_logo.py")
    captured = {}

    def fake_train_reference_models(train_cells):
        captured["train_cells"] = set(train_cells)
        return {"pinn": object(), "lstm": object()}

    def fake_evaluate_models_on_cell(models, cell_id, cycles, capacity, noise_level, seed, conditions):
        captured["eval_cell"] = cell_id
        return build_dummy_result(cell_id, cycles, capacity, capacity)

    monkeypatch.setattr(module, "train_reference_models", fake_train_reference_models)
    monkeypatch.setattr(module, "evaluate_models_on_cell", fake_evaluate_models_on_cell)

    cells = {
        "CELL_A": (np.array([1.0, 2.0, 3.0]), np.array([2.0, 1.8, 1.6])),
        "CELL_B": (np.array([1.0, 2.0, 3.0]), np.array([2.0, 1.7, 1.5])),
        "CELL_C": (np.array([1.0, 2.0, 3.0]), np.array([2.0, 1.9, 1.7])),
    }

    result = module.run_logo_fold("CELL_B", cells)

    assert result.cell_id == "CELL_B"
    assert captured["eval_cell"] == "CELL_B"
    assert captured["train_cells"] == {"CELL_A", "CELL_C"}
    assert "CELL_B" not in captured["train_cells"]


def test_real_data_evaluation_uses_shared_postprocessing_for_all_models():
    class FakeModel:
        def __init__(self, raw_prediction):
            self.raw_prediction = np.asarray(raw_prediction, dtype=np.float64)

        def predict(self, X, **kwargs):
            return self.raw_prediction.copy(), self.raw_prediction.copy(), self.raw_prediction.copy()

    cycles = np.arange(1.0, 7.0)
    capacity = np.array([2.0, 1.92, 1.85, 1.78, 1.70, 1.62])
    raw_prediction = np.array([2.0, 2.05, 1.95, 2.02, 1.88, 1.90])

    result = evaluate_models_on_cell(
        models={"pinn": FakeModel(raw_prediction), "lstm": FakeModel(raw_prediction)},
        cell_id="CELL_X",
        cycles=cycles,
        capacity=capacity,
        noise_level=0.5,
        seed=42,
        conditions=("noisy",),
    )

    pinn_pred = result.evaluations["pinn"]["noisy"].predictions
    lstm_pred = result.evaluations["lstm"]["noisy"].predictions
    assert np.allclose(pinn_pred, lstm_pred)
    assert np.all(np.diff(pinn_pred) <= 1e-10)


def test_validation_scripts_use_protocol_specific_titles():
    same_cell_source = (ROOT / "scripts" / "validate_real_data.py").read_text(encoding="utf-8")
    logo_source = (ROOT / "scripts" / "validate_real_data_logo.py").read_text(encoding="utf-8")

    assert "Same-Cell Noise Robustness Report" in same_cell_source
    assert "Cross-Cell Results" not in same_cell_source
    assert "LOGO Cross-Cell Robustness Report" in logo_source


@pytest.mark.parametrize(
    ("script", "protocol", "artifacts"),
    [
        ("validate_real_data.py", "same_cell", ["real_data_validation.png", "real_data_validation_report.md"]),
        (
            "validate_real_data_logo.py",
            "logo",
            ["real_data_logo_validation.png", "real_data_logo_validation_report.md"],
        ),
        (
            "validate_real_data_stress_suite.py",
            "stress_suite",
            [
                "real_data_stress_suite_details.csv",
                "stress_suite_manifest.json",
                "real_data_stress_suite_seed_summary.csv",
                "real_data_stress_suite_summary.csv",
                "real_data_stress_suite_report.md",
            ],
        ),
    ],
)
def test_validation_runs_isolate_success_and_failure(script, protocol, artifacts, tmp_path, monkeypatch):
    module = load_script_module(script)
    monkeypatch.chdir(tmp_path)
    cells = ["CELL_A", "CELL_B"]
    monkeypatch.setattr(module, "TARGET_CELLS", cells)
    if protocol == "stress_suite":
        monkeypatch.setattr(module, "SEEDS", [42])
        monkeypatch.setattr(module, "CORRUPTIONS", ("gaussian",))
    data_dir = tmp_path / "data" / "calce"
    data_dir.mkdir(parents=True)
    for cell in cells:
        (data_dir / f"{cell}.csv").write_text(
            "cycle,capacity\n" + "".join(f"{i},2.0\n" for i in range(1, 21))
        )

    output_root = tmp_path / "robustness_results"
    output_root.mkdir()
    historical = {name: f"historical {name}".encode() for name in artifacts}
    for name, content in historical.items():
        (output_root / name).write_bytes(content)

    run_root = output_root / "runs" / protocol
    evaluated_cells = []
    second_value = 2.0

    class SyntheticModel:
        def predict(self, X, group_ids):
            cell = group_ids[0]
            evaluated_cells.append(cell)
            mean = np.full(len(X), 2.0)
            if cell == "CELL_B":
                mean[1] = second_value
            return mean, mean, mean

    def fake_train_reference_models(cells, **kwargs):
        (running,) = run_root.glob("*/RUNNING")
        assert running.read_bytes() == b""
        assert not (running.parent / "SUCCESS").exists()
        return {"pinn": SyntheticModel(), "lstm": SyntheticModel()}

    monkeypatch.setattr(module, "train_reference_models", fake_train_reference_models)
    module.main()
    (success,) = run_root.iterdir()
    assert {path.name for path in success.iterdir()} == {*artifacts, "SUCCESS"}
    assert (success / "SUCCESS").read_bytes() == b""
    saved = {name: (success / name).read_bytes() for name in artifacts}
    assert all(saved.values())

    with monkeypatch.context() as patch:
        patch.setattr(module, "TARGET_CELLS", [*cells, "MISSING"])
        module.main()
    (partial,) = set(run_root.iterdir()) - {success}
    assert {path.name for path in partial.iterdir()} == {*artifacts, "PARTIAL"}
    assert (partial / "PARTIAL").read_bytes() == b""
    if protocol == "stress_suite":
        from src.stress_audit import audit, compare

        full = audit(success)
        subset = audit(partial)
        assert full.describe()["detail_rows"] == 8
        assert subset.spec["target_cells"] == [*cells, "MISSING"]
        assert list(subset.spec["cells"]) == cells
        report = (partial / "real_data_stress_suite_report.md").read_text(encoding="utf-8")
        assert "Evaluated cells — CELL_A, CELL_B\n" in report
        assert "Corruption seeds — 42\n" in report
        with pytest.raises(ValueError, match="two SUCCESS"):
            compare(full, subset)

    for second_value in (np.nan, np.inf, -np.inf):
        previous_runs = set(run_root.iterdir())
        evaluated_cells.clear()
        with pytest.raises(InvalidCapacityPredictionError, match="CELL_B"):
            module.main()
        assert evaluated_cells[0] == "CELL_A"
        (failed,) = set(run_root.iterdir()) - previous_runs
        assert [path.name for path in failed.iterdir()] == ["FAILED"]
        assert (failed / "FAILED").read_bytes() == b""

    assert len(list(run_root.iterdir())) == 5

    # A report writer can fail after a plot or CSV has already been written.
    def fail_report(*args, **kwargs):
        (running,) = run_root.glob("*/RUNNING")
        assert not (running.parent / "SUCCESS").exists()
        raise OSError("simulated report write failure")

    second_value = 2.0
    report_writer = "build_markdown_report" if protocol == "stress_suite" else "generate_report"
    monkeypatch.setattr(module, report_writer, fail_report)
    previous_runs = set(run_root.iterdir())
    with pytest.raises(OSError, match="simulated report write failure"):
        module.main()
    (incomplete,) = set(run_root.iterdir()) - previous_runs
    assert (incomplete / "FAILED").is_file()
    assert not (incomplete / "RUNNING").exists()
    assert not (incomplete / "SUCCESS").exists()
    assert {name: (success / name).read_bytes() for name in artifacts} == saved
    assert {name: (output_root / name).read_bytes() for name in artifacts} == historical


@pytest.mark.parametrize(
    ("script", "protocol"), [("validate_real_data.py", "same_cell"), ("validate_real_data_logo.py", "logo")]
)
def test_no_available_cells_mark_run_skipped(script, protocol, tmp_path, monkeypatch):
    module = load_script_module(script)
    monkeypatch.chdir(tmp_path)
    module.main()
    (skipped,) = (tmp_path / "robustness_results" / "runs" / protocol).iterdir()
    assert [path.name for path in skipped.iterdir()] == ["SKIPPED"]
    assert (skipped / "SKIPPED").read_bytes() == b""


def test_readme_real_data_sections_match_current_evidence_state():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    full_results = (ROOT / "docs" / "comprehensive_experimental_results.md").read_text(encoding="utf-8")
    claim_matrix = (ROOT / "docs" / "claim_evidence_matrix.md").read_text(encoding="utf-8")

    assert "### Same-Cell Noise Robustness" in readme
    assert "### LOGO held-out-cell reconstruction" in readme
    assert "### Multi-Seed Corruption Stress Suite" in readme
    assert "docs/comprehensive_experimental_results.md" in readme
    assert "docs/claim_evidence_matrix.md" in readme

    same_cell_section = readme.split("### Same-Cell Noise Robustness", 1)[1].split(
        "### LOGO held-out-cell reconstruction", 1
    )[0]
    assert "cross-cell generalization" not in same_cell_section.lower()
    assert "47.97%" not in same_cell_section
    assert "49.95%" not in same_cell_section
    assert "0.2160" in same_cell_section
    assert "pinn-specific real-data safety advantage" in same_cell_section.lower()

    assert "results pending" not in readme.lower()
    assert "section v." not in readme.lower()
    assert "fairness validation (section v.k)" not in readme.lower()
    assert "does not support cross-cell generalization claims" in full_results.lower()
    assert "multi-seed corruption stress suite" in full_results.lower()
    assert "executed logo calce outputs are present" in claim_matrix.lower()
    assert "bounded safety claim, not a superiority claim" in claim_matrix.lower()
    assert "seeded multi-corruption real-data stress suite" in claim_matrix.lower()


def test_readme_reproducibility_distinguishes_same_cell_logo_and_stress_suite_outputs():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "python scripts/validate_real_data.py" in readme
    assert "python scripts/validate_real_data_logo.py" in readme
    assert "python scripts/validate_real_data_stress_suite.py" in readme
    assert "LOGO validated" not in readme
    assert "LOGO protocol included" not in readme
    assert "pending empirical summary" not in readme.lower()
    assert "real_data_logo_validation.png" in readme
    assert "real_data_logo_validation_report.md" in readme
    assert "real_data_stress_suite_report.md" in readme
    assert "real_data_stress_suite_summary.csv" in readme
    assert "pinn trails lstm on rmse" in readme.lower()
    assert "does not test future forecasting" in readme.lower()
    assert "experiments/logo_capacity_reconstruction" in readme

    logo_figure = ROOT / "robustness_results" / "real_data_logo_validation.png"
    logo_report = ROOT / "robustness_results" / "real_data_logo_validation_report.md"
    stress_report = ROOT / "robustness_results" / "real_data_stress_suite_report.md"
    stress_summary = ROOT / "robustness_results" / "real_data_stress_suite_summary.csv"
    assert logo_figure.exists()
    assert logo_report.exists()
    assert stress_report.exists()
    assert stress_summary.exists()
