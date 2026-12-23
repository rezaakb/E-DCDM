# Data and numerical conventions

The companion Hugging Face dataset supplies numeric NPZ files (no pickled
Python objects), JSON schema/identity metadata, 12 tensor-only CNN checkpoints,
and the original selected-model metric arrays. Use `allow_pickle=False` for NPZs
and `weights_only=True` for checkpoints.

## Training and validation

`datasets/<problem>/training.npz` contains the shared fixed recurrent states:

| Array | Meaning |
|---|---|
| `operator` | Coefficient fields including boundary nodes for Darcy; interior potential for screened Poisson |
| `base_row` | Operator-row index for each state |
| `residual` | Current interior residual, float32 |
| `history_direction`, `history_applied` | Six slots of cached directions and their A-images; slots below `depth` are active |
| `coarse_optimum` | Z computed using the RMS-normalized residual, float64 |
| `depth` | Recurrent depth, 0–6 |
| `public_index` | Underlying source PDE identity; shared across architectures and trajectories |
| `split_code` | 0 training, 1 validation |
| `architecture` | 0 FNO, 1 U-Net |
| `source_objective` | 0 residual-trained source trajectory, 1 energy-trained source trajectory |

The Darcy archive has 2,560 training and 640 validation states, using 160/40
coefficient identities. Screened Poisson has 576/192 states. Splits are by PDE
identity; repeated warm starts/trajectory depths do not create new identities.
The accompanying `training.json` records these conventions.

Losses evaluate residuals, operators, projection and inner products in float64,
while the CNN uses float32. The model receives the unnormalized residual and
normalizes internally. The loss separately uses the float64 RMS-normalized
residual; `coarse_optimum` already uses that scale and must not be normalized
again. Validation equally averages four architecture-by-source-objective cell
means. Both losses use identical state ordering and `seed + epoch` shuffling.
The commands enable deterministic PyTorch algorithms and configure
`CUBLAS_WORKSPACE_CONFIG=:4096:8` before CUDA initialization.

`development.npz` supplies unique underlying training/development PDEs with
`operator`, `operator_index`, `rhs`, `target`, `target_residual`, `public_index`,
and `split_code`. The training command never opens this file. These references
are for error measurement and development experiments, not loss supervision.

## Test inputs and reference solutions

`datasets/<problem>/test.npz` contains:

| Array | Shape / meaning |
|---|---|
| `operator` | Unique stored coefficient/potential rows |
| `operator_index` | One operator-row index for each RHS/reference solution |
| `rhs`, `target` | `[PDE, 62, 62]` forcing and reference solution |
| `target_residual` | True relative residual certificate for each target |
| `initial` | `[scenario, identity, 62, 62]` warm-start solution |
| `sample_index` | `[scenario, identity]` index into RHS/target rows |

The test JSON names scenarios, balanced groups, original identities and source
selection. Darcy uses 1,000 fields from the original FNO MAT release (Zenodo
12529654), source rows 0–999 and the supplied 64 nodal indices. Its 16 warm-start
networks form four equally weighted architecture/data-root groups. These fields
are not the NeuralOperator training-mask population (Zenodo 12784353), even
when their integer index values coincide. Darcy warm starts were regenerated
from the corresponding author-trained models on the exact test coefficients.
Screened Poisson uses source indices 1952–2047 in each of four forcing/architecture
strata. IN/OUT forcings have different RHS/targets; FNO/U-Net share the same PDE
within a forcing stratum. Screened potential masks come from NeuralOperator;
forcing fields come from the CNO RPB release.

Both problems have 64×64 nodal grids, 62×62 interior unknowns, spacing 1/63, and
zero Dirichlet solution boundaries. Darcy uses harmonic-face diffusion and
unit interior forcing. Screened Poisson uses the five-point negative Laplacian
plus the interior potential `25 + 100*mask`; the model sees replicate-padded
potential, not a raw binary mask.

Regenerate targets directly from the released operators and RHS:

```sh
python scripts/prepare_targets.py --problem darcy \
  --input data/datasets/darcy/development.npz --output runs/darcy-targets.npz
```

The command uses float64 Jacobi-PCG with recursive tolerance `1e-12` and a true
relative-residual acceptance threshold of `2e-11`. Stored test references have
true residuals below `2e-12`. Numerically equivalent regenerated targets need
not have identical floating-point bytes.

## Metrics and supported reproduction

Evaluation returns field, energy and true-residual relative errors after
products 2–8, with shape `[product, balanced group, identity]`. Seven learned
corrections follow the product forming the initial residual. Darcy groups first
average networks within each cell, then give the four cells equal weight.
Screened Poisson equally weights its four strata.

The original saved metric arrays in `evaluation/` remain unchanged. Full
inference on the released inputs was checked with PyTorch 2.6.0/CUDA: all four
selected-model mean field/energy/residual endpoints were within 0.004% of those
original arrays. Individual relative differences can be larger near very small
errors (up to 4.1% in the checked Darcy trajectory arrays). This is numerical
reproduction, not a promise of bitwise equality across runtimes or GPUs.

Training from the released cached states is supported; regenerating those
states from every upstream source network is outside this release. The data
are not a complete retraining package for every ablation, 3D, elasticity, or
timing study in the paper. Source credits and dataset terms are in
[THIRD_PARTY.md](THIRD_PARTY.md).
