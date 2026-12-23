# Energy-Decrease Training for Learned Conjugate Directions

Reference implementation of **E-DCDM**, accepted at ICLR 2027.

Reza Akbarian Bafghi · Rahul Sharma · John L. Davenport · Maziar Raissi

[Paper](https://openreview.net/forum?id=bxZoZLJULf) ·
[Checkpoints and evaluation metrics](https://huggingface.co/datasets/rezaakb/E-DCDM)

E-DCDM changes the training objective of a learned conjugate-direction solver.
It maximizes exact one-step energy decrease, normalized by the error energy
visible on a coarse space, while keeping the deployed solver unchanged.
The matched residual objective is included for comparison.

## Install

```sh
python -m pip install -e '.[test]'
python -m pytest -q
python -m ruff check .
```

The implementation and unit tests work without downloading data.
The Python package is named `edcdm`.

## API

```python
from edcdm import (
    DenseDirection2D,
    DirectionHistory,
    conjugate_direction_step,
    normalized_line_energy_loss,
    projected_normalized_line_energy_loss,
    relative_post_step_residual_loss,
)
```

`DenseDirection2D` maps a positive coefficient field `[batch, H+2, W+2]` and
an interior residual `[batch, H, W]` to a direction `[batch, H, W]`.
It normalizes the residual internally and uses 99,737 parameters at the default
width of 28 channels.

Given a matrix-free SPD operator `apply_A`, a cached history, and a current
approximation `x`, one correction is:

```python
direction = model(coefficient, residual)
x, residual, history, decrease = conjugate_direction_step(
    x, residual, direction, history, apply_A
)
```

Start with `DirectionHistory((), ())`. Each correction uses one new operator
product and retains the protected direction and its operator image. Forming the
initial residual requires a separate product. Full-memory storage grows with
the number of corrections.

For training, `normalized_line_energy_loss` returns
`1 - (pᵀr)² / ((pᵀAp) Z)` per batch item. Supply a fixed positive coarse
normalizer `Z = gᵀ G⁻¹ g`, where `g = Vᵀr` and `G = VᵀAV`.
Use the same residual scaling in the numerator and normalizer.
`projected_normalized_line_energy_loss` also applies the cached-history
projection, with gradients flowing through the new direction.

## Released weights and metrics

```sh
python -m pip install -e '.[data]'
hf auth login
python scripts/download_assets.py
python scripts/summarize_results.py
```

Access currently requires an authorized Hugging Face account. Downloads are
pinned to a dataset commit and verified against `configs/assets.json`; differing
local files are preserved. Files are stored under the ignored `data/` folder.

The release contains 12 tensor-only CNN state dictionaries and selected
per-identity evaluation metrics for Darcy and screened Poisson. To load a model:

```python
import torch
from edcdm import DenseDirection2D

model = DenseDirection2D()
state = torch.load("data/checkpoints/darcy/energy/seed-812.pt",
                   map_location="cpu", weights_only=True)
model.load_state_dict(state, strict=True)
model.eval()
```

These weights are specific to the operators and training distributions described
in the paper. The metric files contain solution-, energy-, and residual-error
values, not PDE training inputs or solution targets. Full end-to-end retraining
and the complete historical experiment pipeline are outside this code release.

Energy training can improve solution error while increasing residual error;
coarse-space choice is empirical. This implementation does not establish a
general speed advantage over classical solvers. See the paper for the controlled
comparisons and their limits.

## Layout

```text
src/edcdm/    Direction network, solver, and training objectives
scripts/     Asset download and evaluation-summary commands
tests/       Mathematical and implementation checks
configs/     Versioned asset manifest
```

MIT licensed. Dataset and baseline attribution is in [THIRD_PARTY.md](THIRD_PARTY.md).
