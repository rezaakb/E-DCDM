from __future__ import annotations


import torch

from edcdm import (
    DenseDirection2D,
    DirectionHistory,
    conjugacy_protect,
    conjugate_direction_step,
    dcdm_orthogonalize,
    normalized_line_energy_loss,
    projected_normalized_line_energy_loss,
    relative_post_step_residual_loss,
)


def spd_operator(matrix: torch.Tensor):
    return lambda value: torch.einsum("bij,bj->bi", matrix, value)


def test_dense_model_matches_released_parameter_count_and_shape():
    model = DenseDirection2D()
    assert sum(parameter.numel() for parameter in model.parameters()) == 99_737
    coefficient = 3 + 9 * (torch.rand(2, 10, 10) > 0.5).float()
    residual = torch.randn(2, 8, 8)
    assert model(coefficient, residual).shape == residual.shape


def test_protection_is_conjugate_and_improves_exact_energy_decrease():
    torch.manual_seed(12)
    batch, size, history_size = 4, 9, 3
    raw = torch.randn(batch, size, size, dtype=torch.float64)
    matrix = raw.transpose(1, 2) @ raw + torch.eye(size, dtype=torch.float64)
    operator = spd_operator(matrix)
    directions = tuple(
        torch.randn(batch, size, dtype=torch.float64) for _ in range(history_size)
    )
    applied = tuple(operator(direction) for direction in directions)
    history = DirectionHistory(directions, applied)
    direction = torch.randn(batch, size, dtype=torch.float64)
    protected = conjugacy_protect(direction, history)
    for image in applied:
        assert torch.max(torch.abs((protected * image).sum(1))) < 1.0e-10

    # Construct a residual satisfying P^T r = 0, as at a full-memory solver state.
    residual = torch.randn(batch, size, dtype=torch.float64)
    p = torch.stack(directions, dim=1)
    gram_euclidean = torch.einsum("bki,bli->bkl", p, p)
    coefficients = torch.linalg.solve(
        gram_euclidean, torch.einsum("bki,bi->bk", p, residual)[..., None]
    )[..., 0]
    residual -= torch.einsum("bk,bki->bi", coefficients, p)
    before = (direction * residual).sum(1).square() / (direction * operator(direction)).sum(1)
    after = (protected * residual).sum(1).square() / (protected * operator(protected)).sum(1)
    assert torch.all(after >= before - 1.0e-11)


def test_protection_handles_rank_deficient_history():
    matrix = torch.diag(torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64))[None]
    direction = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
    cached = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    applied = torch.einsum("bij,bj->bi", matrix, cached)
    history = DirectionHistory((cached, cached), (applied, applied))
    protected = conjugacy_protect(direction, history)
    assert torch.isfinite(protected).all()
    assert torch.max(torch.abs((protected * applied).sum(1))) < 1.0e-12


def test_energy_objective_is_scale_invariant_and_solution_free():
    torch.manual_seed(14)
    raw = torch.randn(3, 7, 7, dtype=torch.float64)
    matrix = raw.transpose(1, 2) @ raw + torch.eye(7, dtype=torch.float64)
    residual = torch.randn(3, 7, dtype=torch.float64)
    direction = torch.randn_like(residual)
    normalization = torch.rand(3, dtype=torch.float64) + 0.5
    operator = spd_operator(matrix)
    first = normalized_line_energy_loss(direction, residual, operator, normalization)
    second = normalized_line_energy_loss(4.2 * direction, residual, operator, normalization)
    assert torch.allclose(first, second, atol=1.0e-12)


def test_residual_objective_matches_explicit_exact_line_update():
    torch.manual_seed(16)
    raw = torch.randn(3, 7, 7, dtype=torch.float64)
    matrix = raw.transpose(1, 2) @ raw + torch.eye(7, dtype=torch.float64)
    residual = torch.randn(3, 7, dtype=torch.float64)
    direction = torch.randn_like(residual)
    operator = spd_operator(matrix)
    actual = relative_post_step_residual_loss(direction, residual, operator)
    applied = operator(direction)
    scale = (direction * residual).sum(1) / (direction * applied).sum(1)
    post_step = residual - scale[:, None] * applied
    expected = post_step.square().sum(1) / residual.square().sum(1)
    assert torch.allclose(actual, expected, atol=1.0e-12)


def test_full_memory_step_uses_one_action_and_extends_history():
    torch.manual_seed(17)
    raw = torch.randn(2, 6, 6, dtype=torch.float64)
    matrix = raw.transpose(1, 2) @ raw + torch.eye(6, dtype=torch.float64)
    calls = 0

    def operator(value):
        nonlocal calls
        calls += 1
        return torch.einsum("bij,bj->bi", matrix, value)

    value = torch.zeros(2, 6, dtype=torch.float64)
    residual = torch.randn_like(value)
    updated, updated_residual, history, decrease = conjugate_direction_step(
        value,
        residual,
        torch.randn_like(value),
        DirectionHistory((), ()),
        operator,
    )
    assert calls == 1
    assert len(history.directions) == len(history.applied_directions) == 1
    assert torch.all(decrease >= 0)
    assert torch.allclose(updated_residual, residual - operator(updated))

    calls_before = calls
    _, _, history, _ = conjugate_direction_step(
        updated,
        updated_residual,
        torch.randn_like(value),
        history,
        operator,
    )
    assert calls == calls_before + 1
    assert (
        torch.max(torch.abs((history.directions[1] * history.applied_directions[0]).sum(1)))
        < 1.0e-10
    )


def test_sequential_recurrence_matches_gram_projection_for_conjugate_history():
    matrix = torch.diag(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))[None]
    first = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    second = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64)
    applied = tuple(torch.einsum("bij,bj->bi", matrix, value) for value in (first, second))
    history = DirectionHistory((first, second), applied)
    raw = torch.tensor([[2.0, 3.0, 4.0]], dtype=torch.float64)
    assert torch.allclose(
        dcdm_orthogonalize(raw, history), conjugacy_protect(raw, history), atol=1.0e-12
    )


def test_projection_aware_objective_matches_explicit_deployed_direction():
    torch.manual_seed(15)
    raw = torch.randn(3, 8, 8, dtype=torch.float64)
    matrix = raw.transpose(1, 2) @ raw + torch.eye(8, dtype=torch.float64)
    operator = spd_operator(matrix)
    cached = torch.randn(3, 8, dtype=torch.float64)
    history = DirectionHistory((cached,), (operator(cached),))
    direction = torch.randn(3, 8, dtype=torch.float64, requires_grad=True)
    residual = torch.randn_like(direction)
    normalization = torch.ones(3, dtype=torch.float64)
    actual = projected_normalized_line_energy_loss(
        direction, residual, history, operator, normalization
    )
    protected = conjugacy_protect(direction, history)
    expected = normalized_line_energy_loss(protected, residual, operator, normalization)
    assert torch.allclose(actual, expected, atol=1.0e-12)
    actual.mean().backward()
    assert direction.grad is not None and torch.isfinite(direction.grad).all()


def test_residual_loss_splits_into_minres_residual_and_step_overshoot():
    """Residual loss = minimal-residual loss + (alpha_E - alpha_MR)^2 ||Ap||^2 / ||r||^2."""
    torch.manual_seed(3)
    batch, size = 4, 16
    factor = torch.randn(size, size, dtype=torch.float64)
    matrix = factor @ factor.T + size * torch.eye(size, dtype=torch.float64)

    def operator(vector: torch.Tensor) -> torch.Tensor:
        return vector @ matrix

    direction = torch.randn(batch, size, dtype=torch.float64)
    residual = torch.randn(batch, size, dtype=torch.float64)
    residual_loss = relative_post_step_residual_loss(direction, residual, operator)
    applied = operator(direction)
    rr = (residual * residual).sum(1)
    apap = (applied * applied).sum(1)
    rap = (residual * applied).sum(1)
    alpha_energy = (residual * direction).sum(1) / (direction * applied).sum(1)
    alpha_minres = rap / apap
    minres_loss = 1.0 - rap.square() / (apap * rr)
    overshoot = (alpha_energy - alpha_minres).square() * apap / rr
    assert torch.allclose(residual_loss, minres_loss + overshoot, rtol=1e-12, atol=1e-14)
    assert bool((minres_loss <= residual_loss + 1e-14).all())
