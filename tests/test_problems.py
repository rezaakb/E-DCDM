"""Independent discrete-PDE checks and the released-data workflow."""

import numpy as np
import pytest
import torch

from edcdm.evaluation import evaluate, validate_inputs
from edcdm.model import DenseDirection2D
from edcdm.problems import apply_operator, reference_solve
from edcdm.training import load_training, training_loss, validation_loss


@pytest.mark.parametrize("problem", ["darcy", "screened-poisson"])
def test_operator_and_reference_on_analytic_sine_mode(problem):
    n = 6
    x = torch.arange(1, n + 1, dtype=torch.float64) / (n + 1)
    u = (torch.sin(torch.pi * x[:, None]) * torch.sin(2 * torch.pi * x[None, :]))[None]
    coefficient = torch.full(
        (1, n + 2, n + 2) if problem == "darcy" else (1, n, n), 3.0, dtype=torch.float64
    )
    # Evaluate the analytic eigenvalue in float64, independently of stencil code.
    eigenvalue = (
        4 * (n + 1) ** 2 * (np.sin(np.pi / (2 * (n + 1))) ** 2 + np.sin(np.pi / (n + 1)) ** 2)
    )
    eigenvalue = eigenvalue * 3 if problem == "darcy" else eigenvalue + 3
    rhs = eigenvalue * u
    torch.testing.assert_close(apply_operator(problem, u, coefficient), rhs)
    solved, certificate = reference_solve(problem, coefficient, rhs)
    torch.testing.assert_close(solved, u, rtol=1e-11, atol=1e-12)
    assert certificate.max() < 1e-11
    zero, certificate = reference_solve(problem, coefficient, torch.zeros_like(rhs))
    assert torch.count_nonzero(zero) == 0 and certificate.max() == 0


def training_fixture(tmp_path):
    rng = np.random.default_rng(5)
    count, n = 12, 6
    arrays = {
        "operator": np.ones((2, n + 2, n + 2)) * 3,
        "residual": rng.normal(size=(count, n, n)).astype(np.float32),
        "history_direction": np.zeros((count, 1, n, n), dtype=np.float32),
        "history_applied": np.zeros((count, 1, n, n), dtype=np.float32),
        "coarse_optimum": np.ones(count),
        "base_row": np.tile([0, 1], 6),
        "source_objective": np.tile([0, 0, 1, 1], 3).astype(np.int8),
        "architecture": np.tile([0, 1, 0, 1], 3).astype(np.int8),
        "depth": np.zeros(count, dtype=np.int8),
        "split_code": np.array([0] * 8 + [1] * 4, dtype=np.int8),
        "public_index": np.array([0] * 8 + [1] * 4, dtype=np.int64),
    }
    path = tmp_path / "training.npz"
    np.savez(path, **arrays)
    return path, arrays


def test_training_rejects_targets_and_identity_leakage(tmp_path):
    path, arrays = training_fixture(tmp_path)
    load_training(path)
    arrays["public_index"][-1] = 0
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="overlap"):
        load_training(path)
    arrays["target"] = np.ones((12, 6, 6))
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="schema"):
        load_training(path)


def test_training_backward_and_balanced_validation(tmp_path):
    torch.set_num_threads(1)
    path, _ = training_fixture(tmp_path)
    data = load_training(path)
    model = DenseDirection2D()
    for objective in ["energy", "residual"]:
        model.zero_grad()
        loss = training_loss(
            model, "darcy", objective, data, torch.arange(8), torch.device("cpu")
        )
        loss.mean().backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
        )
        value = validation_loss(
            model, "darcy", objective, data, torch.arange(8, 12), torch.device("cpu"), 2
        )
        assert np.isfinite(value)


def test_inference_uses_inputs_and_targets_and_preserves_grouping():
    torch.set_num_threads(1)
    n = 6
    coefficient = torch.ones((2, n + 2, n + 2), dtype=torch.float64) * 3
    rhs = torch.ones((2, n, n), dtype=torch.float64)
    target, _ = reference_solve("darcy", coefficient, rhs)
    arrays = {
        "operator": coefficient.numpy(),
        "operator_index": np.arange(2),
        "rhs": rhs.numpy(),
        "target": target.numpy(),
        "sample_index": np.tile(np.arange(2), (3, 1)),
        "initial": np.zeros((3, 2, n, n)),
    }
    model = DenseDirection2D()
    result = evaluate(model, "darcy", arrays, [0, 0, 1], torch.device("cpu"), products=3)
    assert all(v.shape == (2, 2, 2) and np.isfinite(v).all() for v in result.values())
    for value in result.values():
        np.testing.assert_array_equal(value[:, 0], value[:, 1])
    arrays["sample_index"][0, 0] = 99
    with pytest.raises(ValueError, match="outside"):
        validate_inputs(arrays, [0, 0, 1])
