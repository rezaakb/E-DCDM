"""Evaluate released models on actual PDE inputs, warm starts and reference solutions."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from .model import DenseDirection2D
from .problems import apply_operator, model_coefficient
from .solver import DirectionHistory, conjugate_direction_step


def validate_inputs(arrays, groups):
    required = {"operator", "operator_index", "rhs", "target", "initial", "sample_index"}
    if not required <= arrays.keys():
        raise ValueError(f"missing evaluation arrays: {sorted(required - arrays.keys())}")
    initial = arrays["initial"]
    if initial.ndim != 4 or len(groups) != len(initial) or not groups:
        raise ValueError(
            "initial must be [scenario, identity, H, H] with one group per scenario"
        )
    if set(groups) != set(range(max(groups) + 1)):
        raise ValueError("group codes must be consecutive from zero")
    samples = arrays["sample_index"]
    indices = arrays["operator_index"]
    if samples.shape != initial.shape[:2] or not np.issubdtype(samples.dtype, np.integer):
        raise ValueError("sample_index must be an integer scenario/identity matrix")
    rhs = arrays["rhs"]
    if (
        rhs.ndim != 3
        or arrays["target"].shape != rhs.shape
        or initial.shape[2:] != rhs.shape[1:]
    ):
        raise ValueError("RHS, targets and warm starts have incompatible shapes")
    if indices.shape != (len(rhs),) or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("operator_index must map every RHS to an operator")
    if samples.min() < 0 or samples.max() >= len(rhs):
        raise ValueError("sample_index outside data")
    if indices.min() < 0 or indices.max() >= len(arrays["operator"]):
        raise ValueError("operator_index outside data")
    if any(not np.isfinite(arrays[k]).all() for k in required):
        raise ValueError("nonfinite benchmark inputs")
    if np.any(arrays["operator"] <= 0):
        raise ValueError("benchmark coefficients/potentials must be positive")


@torch.no_grad()
def evaluate(model, problem, arrays, groups, device, batch_size=32, products=8, limit=None):
    """Return errors [product, balanced group, identity]. Metric-only A calls
    do not count toward the solver's product budget.
    """
    if products < 2 or batch_size < 1 or (limit is not None and limit < 1):
        raise ValueError("invalid evaluation budget, batch size or limit")
    validate_inputs(arrays, groups)
    count = arrays["initial"].shape[1]
    count = min(count, limit) if limit else count
    model.eval()
    scenarios = []
    for scenario in range(len(groups)):
        chunks = {key: [] for key in ("field", "energy", "residual")}
        for start in range(0, count, batch_size):
            stop = min(count, start + batch_size)
            sample = arrays["sample_index"][scenario, start:stop]
            coefficient = (
                torch.from_numpy(arrays["operator"][arrays["operator_index"][sample]])
                .to(device)
                .double()
            )
            rhs = torch.from_numpy(arrays["rhs"][sample]).to(device).double()
            target = torch.from_numpy(arrays["target"][sample]).to(device).double()
            value = (
                torch.from_numpy(arrays["initial"][scenario, start:stop]).to(device).double()
            )

            def operator(v):
                return apply_operator(problem, v, coefficient)

            residual = rhs - operator(value)
            history = DirectionHistory((), ())
            target_l2 = torch.linalg.vector_norm(target.flatten(1), dim=1)
            target_energy = (target * operator(target)).flatten(1).sum(1)
            rhs_l2 = torch.linalg.vector_norm(rhs.flatten(1), dim=1)
            if torch.any(target_l2 <= 0) or torch.any(rhs_l2 <= 0):
                raise ValueError("relative metrics require nonzero targets and RHS")
            records = {key: [] for key in chunks}
            for _ in range(products - 1):
                direction = model(
                    model_coefficient(problem, coefficient), residual.float()
                ).double()
                value, residual, history, _ = conjugate_direction_step(
                    value, residual, direction, history, operator
                )
                error = value - target
                records["field"].append(
                    (torch.linalg.vector_norm(error.flatten(1), dim=1) / target_l2)
                    .cpu()
                    .numpy()
                )
                records["energy"].append(
                    ((error * operator(error)).flatten(1).sum(1).clamp_min(0) / target_energy)
                    .sqrt()
                    .cpu()
                    .numpy()
                )
                records["residual"].append(
                    (
                        torch.linalg.vector_norm((rhs - operator(value)).flatten(1), dim=1)
                        / rhs_l2
                    )
                    .cpu()
                    .numpy()
                )
            for key in chunks:
                chunks[key].append(np.stack(records[key]))
        scenarios.append({key: np.concatenate(chunks[key], axis=1) for key in chunks})
    return {
        key: np.stack(
            [
                np.mean([s[key] for i, s in enumerate(scenarios) if groups[i] == group], axis=0)
                for group in sorted(set(groups))
            ],
            axis=1,
        )
        for key in scenarios[0]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=("darcy", "screened-poisson"), required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--products", type=int, default=8)
    parser.add_argument("--limit", type=int, help="identities per scenario; default: full test")
    parser.add_argument("--output", type=Path, help="save errors [product, group, identity]")
    args = parser.parse_args()
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    directory = args.data / "datasets" / args.problem
    metadata = json.loads((directory / "test.json").read_text())
    with np.load(directory / "test.npz", allow_pickle=False) as source:
        arrays = {k: source[k] for k in source.files}
    model = DenseDirection2D().to(device)
    model.load_state_dict(
        torch.load(args.checkpoint, map_location=device, weights_only=True), strict=True
    )
    result = evaluate(
        model,
        args.problem,
        arrays,
        metadata["scenario_groups"],
        device,
        args.batch_size,
        args.products,
        args.limit,
    )
    print(json.dumps({k: float(v[-1].mean()) for k, v in result.items()}, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            np.savez_compressed(stream, **result)
