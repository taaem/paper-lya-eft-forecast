# Lyman-α Forest 1D Power Spectrum Analysis
![Paper Code](https://img.shields.io/badge/Paper_Code-blueviolet?style=for-the-badge&logo=arxiv&label=Status)
![Julia](https://img.shields.io/badge/Julia-1.13%2B-9558B2?style=for-the-badge&logo=julia)
![License](https://img.shields.io/badge/License-MIT_%2F_CC--BY--4.0-lightgrey?style=for-the-badge)
[![Citation File Format](https://img.shields.io/badge/Citation_File_Format-CFF-blue?style=for-the-badge)](CITATION.cff)

This repository contains a Julia analysis pipeline for top-down EFT modeling of the Lyman-α forest 1D power spectrum. The core 1-loop SPT and EFT modeling code lives in the [`LoopsInTheForest.jl`](LoopsInTheForest.jl/) git submodule; this top-level repository wires it together with data loading, Fisher-forecast helpers, and the stage-by-stage entry-point scripts in `scripts/`.

## Setup

`LoopsInTheForest.jl` is included as a git submodule, so after cloning make sure it is checked out:

```sh
git submodule update --init
```

The analysis uses Julia dependencies declared in `Project.toml` (which sources `LoopsInTheForest.jl` locally via `[sources]`).

```julia
using Pkg
Pkg.instantiate()
```

The Python package `classy` must be installed manually in a dedicated Python environment. It is not managed by this repository. The results in this repository were produced with `classy` v3.4.2.

Set `PythonCall.jl` to that interpreter before launching Julia, for example in `~/.julia/config/startup.jl`:

```julia
ENV["JULIA_PYTHONCALL_EXE"] = "/home/user/environments/classy_env/bin/python"
```

Core packages used by the analysis include `PythonCall.jl`, `Turing.jl`, `ForwardDiff.jl`, `CairoMakie`, `Contour.jl`, `PairPlots`, and the local `LoopsInTheForest.jl` package.

## Repository Layout

- `scripts/`: analysis entry points and plotting scripts; detailed script notes live in `scripts/README.md`
- `modules/`: small local Julia modules that are not registered packages, currently the `CLASS.jl` wrapper
- `LoopsInTheForest.jl/`: git submodule implementing the one-loop SPT and Lyman-α EFT model; see its own [README](LoopsInTheForest.jl/README.md) and [documentation](https://klocke.science/projects/LoopsInTheForest.jl/)
- `data/`: local input data and generated mock datasets
- `results/`: generated forecasts, cached spectra, and figures
- `external/`: external inputs that are required locally but are not redistributed with the repository

## Module Overview

- `LoopsInTheForest.jl` (submodule): one-loop SPT power spectra, 1D projection and interpolation utilities, and the Lyα EFT bias/nuisance parametrizations and Turing models used throughout the analysis
- `modules/CLASS.jl`: wrapper around the Python `classy` interface, including linear power-spectrum generation, growth functions, Hubble rates, and transfer-function extraction
- `scripts/00-setup.jl`: shared imports, fiducial cosmology, data loaders, and Fisher-matrix/plotting helpers included by the other scripts

## Data And External Inputs

- `data/DESI-DR1-QMLE/`: local DESI DR1 FITS inputs. The repository includes a short provenance note in `data/DESI-DR1-QMLE/README.md`, but the FITS files themselves are not tracked in git.
- `data/SHERWOOD/`: intentionally absent from the repository. The analysis expects Sherwood simulation files locally, but they are not redistributed here because redistribution rights are unavailable.
- `data/MOCK/`: generated mock datasets produced by the analysis scripts.
- `external/planck-chains/`: expected location for Planck chain products used by the Planck-comparison helpers in `scripts/00-setup.jl` (e.g. `sample_from_planck`). These files are external inputs and are not redistributed here.

Third-party data products remain under their upstream terms. This repository does not relicense DESI, Sherwood, Planck, or other externally obtained data.

## Running The Pipeline

The main analysis flow is:

1. `scripts/01-sherwood.jl`
2. `scripts/02-generate-mocks-baseline.jl`
3. `scripts/03-analysis-dm-models.jl`
4. `scripts/04-analysis-running.jl`
5. `scripts/05-figures-dm-models.jl`
6. `scripts/06-figures-running.jl`
7. `scripts/07-dm-compressed-constraints.jl`
8. `scripts/08-dm-models-gridscans.jl`
9. `scripts/09-figures-dm-models-gridscans.jl`

`scripts/00-setup.jl` is a shared include used by the other scripts and is not normally run on its own.

`results/08-dm-mock-scan.jld2` is not tracked in git because of its size, so `scripts/08-dm-models-gridscans.jl` must be run before `scripts/09-figures-dm-models-gridscans.jl`.

## Licensing

- Source code in this repository (outside `LoopsInTheForest.jl/`, which has its own MIT license) is licensed under the MIT License. See `LICENSE`.
- Original documentation in this repository and original generated outputs in `results/` are made available under CC BY 4.0. See `LICENSES/CC-BY-4.0.txt`.
- Third-party data and external chains are not covered by those licenses and remain subject to their upstream terms. See `LICENSES/THIRD-PARTY.md`.

## Citation

If you use this repository in your research, please cite:
```bibtex
@article{Klocke:2026euo,
    author = "Klocke, Tim-Leon and Bringmann, Torsten and Garny, Mathias",
    title = "{What would it take to robustly identify deviations from cold dark matter in the Lyman-$α$ forest?}",
    eprint = "2612.02564",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.CO",
    reportNumber = "TUM-HEP-1623/26",
    month = "12",
    year = "2026"
}
```
See [`CITATION.cff`](CITATION.cff) for machine-readable citation metadata.
