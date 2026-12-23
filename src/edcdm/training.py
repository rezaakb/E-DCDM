"""Matched-state training from released numeric arrays, without solution labels."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

from .model import DenseDirection2D
from .objectives import normalized_line_energy_loss, relative_post_step_residual_loss
from .problems import apply_operator, model_coefficient

TRAINING_KEYS = {
    "operator",
    "residual",
    "history_direction",
    "history_applied",
    "coarse_optimum",
    "base_row",
    "source_objective",
    "depth",
    "split_code",
    "architecture",
    "public_index",
}


def load_training(path: Path) -> dict[str, torch.Tensor]:
    with np.load(path, allow_pickle=False) as source:
        if set(source.files) != TRAINING_KEYS:
            raise ValueError("unexpected label-free training schema")
        data = {
            key: torch.from_numpy(np.ascontiguousarray(source[key])) for key in source.files
        }
    count = len(data["residual"])
    if any(len(data[k]) != count for k in TRAINING_KEYS - {"operator"}):
        raise ValueError("training row counts differ")
    if data["base_row"].min() < 0 or data["base_row"].max() >= len(data["operator"]):
        raise ValueError("operator index outside data")
    if set(data["split_code"].tolist()) != {0, 1}:
        raise ValueError("expected training=0 and validation=1")
    train = set(data["public_index"][data["split_code"] == 0].tolist())
    valid = set(data["public_index"][data["split_code"] == 1].tolist())
    if train & valid:
        raise ValueError("PDE identities overlap across splits")
    return data


def training_loss(model, problem, objective, data, rows, device):
    residual = data["residual"][rows].to(device).double()
    coefficient = data["operator"][data["base_row"][rows]].to(device).double()
    normalized = (
        residual / residual.square().mean((1, 2)).sqrt().clamp_min(1e-12)[:, None, None]
    )
    direction = model(model_coefficient(problem, coefficient), residual.float()).double()
    histories = data["history_direction"][rows].to(device).double()
    applied_histories = data["history_applied"][rows].to(device).double()
    depths = data["depth"][rows].to(device)
    for index in range(histories.shape[1]):
        old, applied = histories[:, index], applied_histories[:, index]
        denominator = (old * applied).flatten(1).sum(1).clamp_min(1e-20)
        projection = (direction * applied).flatten(1).sum(1) / denominator
        direction = (
            direction - (depths > index)[:, None, None] * projection[:, None, None] * old
        )

    def operator(value):
        return apply_operator(problem, value, coefficient)

    if objective == "residual":
        return relative_post_step_residual_loss(direction, normalized, operator, epsilon=1e-20)
    if objective == "energy":
        return normalized_line_energy_loss(
            direction,
            normalized,
            operator,
            data["coarse_optimum"][rows].to(device).double(),
            epsilon=1e-20,
        )
    raise ValueError(objective)


@torch.no_grad()
def validation_loss(model, problem, objective, data, rows, device, batch_size):
    model.eval()
    values = torch.cat(
        [
            training_loss(model, problem, objective, data, batch, device).cpu()
            for batch in rows.split(batch_size)
        ]
    )
    cells = 2 * data["architecture"][rows] + data["source_objective"][rows]
    means = [values[cells == cell].mean().item() for cell in range(4)]
    if not np.isfinite(means).all():
        raise ValueError("validation requires all four architecture/source cells")
    return float(np.mean(means))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=("darcy", "screened-poisson"), required=True)
    parser.add_argument("--objective", choices=("energy", "residual"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--clip", type=float, default=1.0, help="gradient norm; 0 disables")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0 or args.clip < 0:
        parser.error("invalid training parameters")
    if args.output.exists():
        raise FileExistsError(args.output)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    data = load_training(args.data / "datasets" / args.problem / "training.npz")
    train_rows = torch.nonzero(data["split_code"] == 0).flatten()
    valid_rows = torch.nonzero(data["split_code"] == 1).flatten()
    model = DenseDirection2D().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    best, best_epoch, best_state = float("inf"), -1, None
    for epoch in range(args.epochs):
        generator = torch.Generator().manual_seed(args.seed + epoch)
        order = train_rows[torch.randperm(len(train_rows), generator=generator)]
        model.train()
        for rows in order.split(args.batch_size):
            loss = training_loss(model, args.problem, args.objective, data, rows, device).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.clip, error_if_nonfinite=True
                )
            optimizer.step()
        current = validation_loss(
            model, args.problem, args.objective, data, valid_rows, device, args.batch_size
        )
        if current < best:
            best, best_epoch = current, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(json.dumps({"epoch": epoch + 1, "validation_objective": current}), flush=True)
    if best_state is None:
        raise RuntimeError("no finite validation checkpoint")
    args.output.mkdir(parents=True)
    torch.save(best_state, args.output / "model.pt")
    summary = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    summary.update(
        best_epoch=best_epoch + 1,
        validation_objective=best,
        train_rows=len(train_rows),
        validation_rows=len(valid_rows),
    )
    (args.output / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
