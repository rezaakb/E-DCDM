"""Regenerate float64 reference solutions from an evaluation-input NPZ."""

import argparse
from pathlib import Path

import numpy as np
import torch

from edcdm.problems import reference_solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=("darcy", "screened-poisson"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    with np.load(args.input, allow_pickle=False) as source:
        data = {k: source[k] for k in source.files if k not in ("target", "target_residual")}
    targets, certificates = [], []
    for start in range(0, len(data["rhs"]), 32):
        stop = start + 32
        coefficient = data["operator"][data["operator_index"][start:stop]]
        target, certificate = reference_solve(
            args.problem,
            torch.from_numpy(coefficient).to(args.device).double(),
            torch.from_numpy(data["rhs"][start:stop]).to(args.device).double(),
        )
        targets.append(target.cpu().numpy())
        certificates.append(certificate.cpu().numpy())
    data.update(target=np.concatenate(targets), target_residual=np.concatenate(certificates))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **data)
    print(
        f"Saved {len(data['target'])} targets; max true residual {max(data['target_residual']):.3g}"
    )


if __name__ == "__main__":
    main()
