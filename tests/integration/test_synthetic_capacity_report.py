import json
import os
import subprocess
import sys


def test_synthetic_report_cli_preserves_success_after_invalid_prediction(tmp_path, project_root):
    script = project_root.resolve() / "examples" / "synthetic_capacity_report.py"
    runs = tmp_path / "robustness_results" / "runs" / "synthetic"
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "MPLCONFIGDIR": str(tmp_path / "mpl")}

    def run(*args):
        return subprocess.run(
            [sys.executable, str(script), *args], cwd=tmp_path, env=env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90, check=False,
        )

    valid = run()
    assert valid.returncode == 0, valid.stdout
    (success,) = runs.iterdir()
    assert str(success.resolve()) in valid.stdout
    assert {p.name for p in success.iterdir()} == {"SUCCESS", "report.json"}
    report_path = success / "report.json"
    original_report = report_path.read_bytes()
    report = json.loads(original_report)
    metrics = {"rmse_ah": 0.5, "upward_steps": 0, "adjacent_pairs": 2, "violation_rate_percent": 0.0}
    assert report["source"] == "synthetic" and report["status"] == "SUCCESS"
    assert {key: report[key] for key in metrics} == metrics

    invalid = run("--inject-nan")
    assert invalid.returncode == 1, invalid.stdout
    (failed,) = set(runs.iterdir()) - {success}
    assert str(failed.resolve()) in invalid.stdout
    assert {p.name for p in failed.iterdir()} == {"FAILED", "failure.json"}
    failure = json.loads((failed / "failure.json").read_bytes())
    assert failure["source"] == "synthetic" and failure["status"] == "FAILED"
    assert "output index 1" in failure["error"]
    assert metrics.keys().isdisjoint(failure)
    assert report_path.read_bytes() == original_report and (success / "SUCCESS").is_file()
