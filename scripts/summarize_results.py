"""Print the eight-product error endpoints from the released evaluation metrics."""

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(directory: Path) -> dict:
    metadata = json.loads((directory / "metadata.json").read_text())
    report = {}
    for key in ("darcy", "screened_poisson"):
        dataset = metadata[key]
        with np.load(directory / dataset["file"], allow_pickle=False) as arrays:
            report[key] = {
                metric: dict(
                    zip(
                        metadata["objectives"],
                        arrays[metric][:, -1].reshape(2, -1).mean(axis=1).tolist(),
                    )
                )
                for metric in metadata["metrics"]
            }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path(__file__).resolve().parents[1] / "data"
    )
    args = parser.parse_args()
    print(json.dumps(summarize(args.data), indent=2))


if __name__ == "__main__":
    main()
