# Energy-Decrease Training for Learned Conjugate Directions

Reference implementation of **E-DCDM**, accepted at ICLR 2027.

Reza Akbarian Bafghi · Rahul Sharma · John L. Davenport · Maziar Raissi

[Paper](https://openreview.net/forum?id=bxZoZLJULf) ·
[Datasets and checkpoints](https://huggingface.co/datasets/rezaakb/E-DCDM)

E-DCDM trains learned conjugate directions to maximize exact one-step energy
decrease, normalized by error energy visible on a coarse space. It changes the
training objective while retaining the deployed solver. The matched residual
objective is included for comparison.

## Install and download

```sh
python -m pip install -e '.[data,test]'
python scripts/download_assets.py --problem darcy
```

Omit `--problem` to fetch both Darcy and screened Poisson. Downloads are pinned
to a Hugging Face commit and checked against `configs/assets.json`. Data live
under the ignored `data/` directory; differing local files are preserved.

## Evaluate a released model

```sh
python scripts/evaluate.py --problem darcy \
  --checkpoint data/checkpoints/darcy/energy/seed-812.pt --limit 8
```

Omit `--limit` to evaluate all 1,000 identities across 16 Darcy warm-start
networks. Use `--device cuda` for GPU inference. The screened-Poisson test has
96 identities in four strata; its selected energy model is `seed-823.pt` and
its residual model is `seed-822.pt`. Evaluation runs the model on PDE inputs,
warm starts and reference solutions. It does not simply print saved metrics.

```sh
python scripts/download_assets.py  # fetch both problems before summarizing both
python scripts/summarize_results.py
```

The latter command separately summarizes the original saved metric arrays.

## Train either objective

```sh
python scripts/train.py --problem darcy --objective energy --seed 811 \
  --device cuda --output runs/darcy-energy-811
python scripts/train.py --problem darcy --objective residual --seed 811 \
  --device cuda --output runs/darcy-residual-811
```

The primary recipe uses 1,000 epochs, Adam at `1e-4`, batch size 32, and gradient
clipping at 1. Use `--epochs 1` for a smoke run. Darcy paired seeds are 811–813;
screened-Poisson seeds are 821–823. Both objectives read the same released
recurrent states and cached histories, use sequential full-memory projection,
and select a checkpoint by their own balanced validation objective. Checkpoints
are tensor-only state dictionaries. Output directories are never overwritten.

Training reads no reference solutions. The dataset also supplies reference
solutions for evaluation and development; being solution-free during training
does not make those targets unnecessary. [DATA.md](DATA.md) describes all arrays,
identity splits, normalization, reference-target regeneration, and provenance.

## Scope

This release supports training from the fixed primary 2D recurrent-state data
and evaluating all 12 supplied CNN checkpoints. It includes the actual PDE
coefficients/potentials, right-hand sides, warm-start predictions and reference
solutions. It does not regenerate the upstream warm-start networks or cover
every auxiliary experiment in the paper. Historical development folders and
logs are outside this implementation.

The loss is empirical: lower solution error can coexist with higher residual
error, and coarse-space selection depends on the problem. The results do not
establish a general wall-clock advantage over classical solvers or AMG.

## Package and checks

`src/edcdm/` contains the network, solver, objectives, two PDE operators, and
training/evaluation functions. `scripts/` provides the commands above;
`tests/` checks mathematical and workflow behavior. One solver correction uses
one new operator product, and seven corrections plus the initial residual use
eight products. Extra operator calls for reporting errors are not solver steps.

```python
from edcdm import DenseDirection2D, DirectionHistory, conjugate_direction_step
```

```sh
python -m pytest -q
python -m ruff check .
```

Code and author-trained weights are MIT licensed. Benchmark data are CC BY 4.0;
source-specific attribution and transformations appear in
[THIRD_PARTY.md](THIRD_PARTY.md) and in the dataset's notices.

## Citation

If you use this code, data, or checkpoints, please cite:

```bibtex
@inproceedings{akbarianbafghi2027edcdm,
  title = {Energy-Decrease Training for Learned Conjugate Directions},
  author = {Akbarian Bafghi, Reza and Sharma, Rahul and Davenport, John L. and Raissi, Maziar},
  booktitle = {International Conference on Learning Representations},
  year = {2027},
  url = {https://openreview.net/forum?id=bxZoZLJULf}
}
```
