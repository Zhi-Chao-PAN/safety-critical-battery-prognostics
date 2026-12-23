"""Runtime coverage for CPU validation and the optional SPM constraint."""

from typing import get_type_hints

import pytest
import torch

from src.infrastructure import PINNConfig, TrainingLoop


@pytest.mark.parametrize(("criterion", "expected"), [(None, 5.0), (torch.nn.L1Loss(), 2.0)])
def test_validation_uses_configured_criterion(criterion, expected):
    config = PINNConfig(hardware={"device": "cpu"}, train={"epochs": 1}, monitor={"enable_monitoring": False})
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    batch = (torch.ones((2, 1)), torch.tensor([1.0, 3.0]))
    results = TrainingLoop(config).train(model, [batch], [batch], optimizer=optimizer, loss_fn=criterion)
    assert results["final_loss"] == expected
    assert results["best_loss"] == expected


def test_spm_constraint_parameters_resolve_on_cpu():
    from src.physics.electrochemistry.spm import create_spm_constraint

    constraint = create_spm_constraint(device="cpu")
    assert get_type_hints(constraint.get_parameters)["return"] == dict[str, torch.Tensor]
    params = constraint.get_parameters()
    assert set(params) == {"D_s_a", "D_s_c"}
    assert all(value.requires_grad and torch.isfinite(value) for value in params.values())
