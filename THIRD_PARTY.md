# Sources and attribution

The learned-direction architecture and residual objective follow Kaneda et al.,
*A Deep Conjugate Direction Method for Iteratively Solving Linear Systems*,
ICML 2023. [Paper](https://proceedings.mlr.press/v202/kaneda23a.html) ·
[Upstream implementation](https://github.com/ayano721/2023_DCDM).
This release implements the 2D adaptation in PyTorch. It does not vendor the
upstream DCDM code, pretrained models, or fluid-pressure dataset.

## Benchmark sources

- **Dataset for MRes Thesis: Probabilistic Operator Learning for Climate Model Parameterisation** — Cowperthwaite, Thomas, 2024-06-25. [Source](https://zenodo.org/records/12529654); [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Darcy Flow Dataset** — NeuralOperator Team, 2021. [Source](https://zenodo.org/records/12784353); [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Representative PDE Benchmarks (RPB) - Convolutional Neural Operators for robust and accurate learning of PDEs** — Raonic, Bogdan, 2023-05. [Source](https://zenodo.org/records/10406879); [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The original FNO dataset/method is also credited to Li et al., *Fourier Neural
Operator for Parametric Partial Differential Equations*, ICLR 2021. The CNO
benchmark accompanies Raonic et al., *Convolutional Neural Operators for robust
and accurate learning of PDEs*.

## Changes and derived data

Darcy development masks use the NeuralOperator release. Primary test coefficients
are the first 1,000 original FNO MAT fields mirrored in record 12529654, sampled
at the explicit 64 nodal indices in the dataset metadata. Binary masks become
coefficients `3 + 9*mask`. Screened-Poisson potentials use NeuralOperator masks
as `25 + 100*mask`; IN/OUT forcing fields use the CNO RPB release. Fields are
cropped to the interior where documented. Identity/split metadata preserves
source population and ordering; equal integer indices from different releases
are not interchangeable.

Reference solutions are generated for the paper's discrete operators; they are
not assumed identical to the upstream benchmark's solution labels. Warm-start
predictions, recurrent states, cached products, coarse normalizers and numerical
errors are author-generated derived data. Training/validation/test splits and
transformations are described in DATA.md and dataset metadata. The warm starts
use author-trained FNO/U-Net models; upstream neural-network code and pretrained
weights are not redistributed here. FNO implementation provenance is
[NeuralOperator](https://github.com/neuraloperator/neuraloperator), and U-Net
architecture provenance is [PDEBench](https://github.com/pdebench/PDEBench).

## License scope

Author-written code and the released author-trained direction-network weights
are MIT licensed. PDE benchmark arrays and metadata are provided under CC BY
4.0, with these source notices and change descriptions. The code's MIT license
does not replace upstream dataset terms. Dataset LICENSES/ contains both full
license texts. The creators do not endorse this derived benchmark.
