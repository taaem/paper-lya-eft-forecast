# Scripts

This directory contains the entry-point scripts for the analysis pipeline. `00-setup.jl` provides shared imports, path handling, data loaders, and Fisher-matrix helpers that are included by the other scripts.

## Recommended Order

1. `00-setup.jl` is included by the other scripts and normally does not need to be run directly.
2. `01-sherwood.jl`
3. `02-generate-mocks-baseline.jl`
4. `03-analysis-dm-models.jl`
5. `04-analysis-running.jl`
6. `05-figures-dm-models.jl`
7. `06-figures-running.jl`

## Script Summary

### `00-setup.jl`

Shared setup used by the analysis scripts.

Main responsibilities:
- loads packages and local modules from `src/`
- defines `load_data` for `:DESI`, `:SHERWOOD`, and `:MOCK`
- defines `get_paths`, `set_plot_defaults`, and Fisher-matrix helper routines

### `01-sherwood.jl`

Fits the EFT model to Sherwood simulation measurements to validate the baseline modeling without metal or HCD contamination terms.

Primary outputs:
- `results/01-sherwood-best-fit.txt`
- `results/01-sherwood-ps1d.pdf`
- `results/pslin_sherwood.h5`

### `02-generate-mocks-baseline.jl`

Builds the baseline mock dataset from DESI-like inputs, interpolates nuisance parameters, and computes the baseline Fisher matrix for bias and contamination parameters.

Primary outputs:
- `data/MOCK/mock_lcdm.jld2`
- `results/02-mock-ps1d.pdf`
- `results/02-contaminations.pdf`
- `results/02-corr-mock-test.pdf`
- `results/FIM-mock.jld2`

### `03-analysis-dm-models.jl`

Performs the profile-likelihood scan for the dark-matter suppression model parameterized by `α` and `δ`, using the mock dataset from `02-generate-mocks-baseline.jl`.

Primary outputs:
- `results/03-delta-profile.jld2`

### `04-analysis-running.jl`

Computes Fisher forecasts for primordial parameters in both the standard and compressed parameter bases, and derives the Planck comparison samples used by the running-analysis figures.

Primary outputs:
- `results/FIM-Asns.jld2`
- `results/FIM-Asnsαs.jld2`
- `results/FIM-Δ2starnstar.jld2`
- `results/FIM-Δ2starnstarαstar.jld2`
- `results/04-planck-samples.jld2`

External requirement:
- Planck chain products must be available locally under `external/planck-chains/`

### `05-figures-dm-models.jl`

Generates the publication-style exclusion plot from `results/03-delta-profile.jld2`.

Primary outputs:
- `results/03-delta-profile.pdf`

### `06-figures-running.jl`

Builds the main running-analysis visualizations from the Fisher matrices and Planck samples.

Primary outputs:
- `results/06-pairplot-combined.pdf`
- `results/06-PCA-decomposition-Asns.pdf`
- `results/06-corr-δΔ2starδnstarδαstar.pdf`
- `results/06-PCA-decomposition-δΔ2starδnstarδαstar.pdf`
