from unittest.mock import Mock

import numpy as np
import pytest

from src.evaluation.real_data_validation import (
    InvalidCapacityPredictionError,
    InvalidTrajectoryError,
    evaluate_models_on_signals,
    load_calce_cell,
)


@pytest.mark.parametrize(
    ("csv", "message"),
    [
        ("cycle,charge\n1,2", "one capacity"),
        ("cycle,capacity,cycle\n1,2,3", "one cycle"),
        ("cycle,capacity\n1,2,3", "record 2"),
        ("cycle,capacity\n1,2\n\n2,3", "record 3"),
        ("cycle,capacity\n", "nonempty"),
        ("cycle,capacity\n1,2\n1,1", "strictly at index 1"),
        ("cycle,capacity\n2,2\n1,1", "strictly at index 1"),
        ("cycle,capacity\n1,inf", "capacity: non-finite"),
        ("cycle,capacity\n,1", "cycle: non-finite"),
        ("cycle,capacity\n1,abc", "numeric"),
        ('cycle,capacity\n1,"oops', "malformed CSV"),
    ],
)
def test_corrupt_cell_is_rejected_before_training(tmp_path, csv, message):
    path = tmp_path / "CELL_X.csv"
    path.write_text(csv, encoding="utf-8")
    with pytest.raises(InvalidTrajectoryError, match=message) as exc:
        load_calce_cell(path)
    assert path.name in str(exc.value)


def test_accepts_gaps_bom_and_extra_columns(tmp_path):
    path = tmp_path / "CELL_X.csv"
    path.write_text('capacity,note,cycle\n2.0,"a,b",1\n1.5,c,3\n', encoding="utf-8-sig")
    cycles, capacity = load_calce_cell(path)
    np.testing.assert_array_equal(cycles, [1, 3])
    np.testing.assert_array_equal(capacity, [2, 1.5])


@pytest.mark.parametrize(
    ("cycles", "truth", "signal", "message"),
    [
        ([0, 1], [[2], [1]], [2, 1], "capacity: expected"),
        ([0, 1], [1], [2, 1], "capacity: expected 2"),
        ([0, 1], [2, 1], [1], "condition=noisy: expected 2"),
        ([0, 1], [2, 1], [2, np.nan], "condition=noisy: non-finite"),
        ([0, 0], [2, 1], [2, 1], "strictly"),
    ],
)
def test_checks_all_trajectories_before_any_inference(cycles, truth, signal, message):
    model = Mock()
    with pytest.raises(InvalidTrajectoryError, match=message):
        evaluate_models_on_signals({"stub": model}, "CELL_X", cycles, truth, {"clean": truth, "noisy": signal})
    model.predict.assert_not_called()


def test_finite_predictions_cannot_produce_infinite_scores():
    model = Mock()
    model.predict.return_value = np.full(2, 1e200)
    with pytest.raises(InvalidCapacityPredictionError, match="non-finite RMSE"):
        evaluate_models_on_signals({"stub": model}, "CELL_X", [1, 2], [2, 1], {"clean": [2, 1]})
