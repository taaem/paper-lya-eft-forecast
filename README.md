# Lyman-α Forest 1D Power Spectrum Analysis

This repository contains a Julia analysis pipeline for top-down EFT modeling of the Lyman-α forest 1D power spectrum. The current tree is organized around reusable modules in `src/` and stage-by-stage entry-point scripts in `scripts/`.

## Setup

The analysis uses Julia dependencies declared in `Project.toml`.

```julia
using Pkg
Pkg.instantiate()
```

The Python package `classy` must be installed manually in a dedicated Python environment. It is not managed by this repository.

Set `PythonCall.jl` to that interpreter before launching Julia, for example in `~/.julia/config/startup.jl`:

```julia
ENV["JULIA_PYTHONCALL_EXE"] = "/home/user/environments/classy_env/bin/python"
```

Core packages used by the analysis include `PythonCall.jl`, `Turing.jl`, `ForwardDiff.jl`, `CairoMakie`, `PairPlots`, and the local cosmology code in `src/`.

## Repository Layout

- `scripts/`: analysis entry points and plotting scripts; detailed script notes live in `scripts/README.md`
- `src/`: reusable Julia modules implementing the cosmology and EFT model
- `data/`: local input data and generated mock datasets
- `results/`: generated forecasts, cached spectra, and figures
- `external/`: external inputs that are required locally but are not redistributed with the repository

## Module Overview

- `src/CosmoCore.jl`: shared numerical cosmology utilities, including one-loop SPT, 1D projection, interpolation, and helper routines from `src/CosmoCore/`
- `src/CLASS.jl`: wrapper around the Python `classy` interface, including linear power-spectrum generation, growth functions, and transfer-function extraction
- `src/LyaTopEFT.jl`: Lyα EFT model definitions, nuisance and bias parametrizations, 1D power-spectrum construction, and the Turing models used in the analyses

## Data And External Inputs

- `data/DESI-DR1-QMLE/`: local DESI DR1 FITS inputs. The repository includes a short provenance note in `data/DESI-DR1-QMLE/README.md`, but the FITS files themselves are not tracked in git.
- `data/SHERWOOD/`: intentionally absent from the repository. The analysis expects Sherwood simulation files locally, but they are not redistributed here because redistribution rights are unavailable.
- `data/MOCK/`: generated mock datasets produced by the analysis scripts.
- `external/planck-chains/`: expected location for Planck chain products used by `scripts/04-analysis-running.jl`. These files are external inputs and are not redistributed here.

Third-party data products remain under their upstream terms. This repository does not relicense DESI, Sherwood, Planck, or other externally obtained data.

## Running The Pipeline

The main analysis flow is:

1. `scripts/01-sherwood.jl`
2. `scripts/02-generate-mocks-baseline.jl`
3. `scripts/03-analysis-dm-models.jl`
4. `scripts/04-analysis-running.jl`
5. `scripts/05-figures-dm-models.jl`
6. `scripts/06-figures-running.jl`

`scripts/00-setup.jl` is a shared include used by the other scripts and is not normally run on its own.

## Licensing

- Source code in `src/` and `scripts/` is licensed under the MIT License. See `LICENSE`.
- Original documentation in this repository and original generated outputs in `results/` are made available under CC BY 4.0. See `LICENSES/CC-BY-4.0.txt`.
- Third-party data and external chains are not covered by those licenses and remain subject to their upstream terms. See `LICENSES/THIRD-PARTY.md`.

## Notes

AI tools were used only for documentation support and for discussion/debugging during development, not for code generation; code changes were reviewed and applied by the authors.
