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
8. `07-dm-compressed-constraints.jl`
9. `08-dm-models-gridscans.jl`
10. `09-figures-dm-models-gridscans.jl`

## Script Summary

### `00-setup.jl`

Shared setup used by the analysis scripts.

Main responsibilities:
- loads packages, the `LoopsInTheForest` package, and the local `modules/CLASS.jl` wrapper
- defines the fiducial cosmology, redshift range, and dark-matter/scenario grids used across scripts
- defines `load_data` for `:DESI`, `:SHERWOOD`, and `:MOCK`
- defines `get_paths`, `set_plot_defaults`, and Fisher-matrix helper routines (including Planck-comparison helpers such as `sample_from_planck`)

### `01-sherwood.jl`

Fits the EFT model to Sherwood simulation measurements to validate the baseline modeling without metal or HCD contamination terms.

Primary outputs:
- `results/01-sherwood-best-fit.txt`
- `results/01-sherwood-ps1d.pdf`

### `02-generate-mocks-baseline.jl`

Builds the baseline mock dataset from DESI-like inputs, computes illustrative EFT-only and full-model fits, and computes the baseline Fisher matrix for bias and contamination parameters.

Primary outputs:
- `data/MOCK/mock_lcdm.jld2`
- `results/02-eft-only-best-fit.txt`
- `results/02-full-best-fit.txt`
- `results/02-mock-ps1d.pdf`
- `results/02-mock-ps1d-fr.pdf`
- `results/02-contaminations.pdf`
- `results/02-mock-corr.pdf`
- `results/02-mock-pca.pdf`

### `03-analysis-dm-models.jl`

Performs the profile-likelihood scan for the dark-matter suppression model parameterized by `α` and `δ`, using the mock dataset from `02-generate-mocks-baseline.jl`.

Primary outputs:
- `results/03-delta-profile.jld2`

### `04-analysis-running.jl`

Computes Fisher forecasts for primordial parameters in both the standard and compressed parameter bases.

Primary outputs:
- `results/04-fisher-run-run.jld2`
- `results/04-fisher-run-run-forecast.jld2`
- `results/04-fisher-compressed.jld2`
- `results/04-fisher-compressed-fullrange.jld2`

### `05-figures-dm-models.jl`

Generates the publication-style exclusion plots from `results/03-delta-profile.jld2`.

Primary outputs:
- `results/05-delta-profile.pdf`
- `results/05-delta-profile-compare-shapes.pdf`
- `results/05-delta-profile-forecast.pdf`
- `results/05-example-ps-suppression.pdf`

### `06-figures-running.jl`

Builds the main running-analysis visualizations from the Fisher matrices computed in `04-analysis-running.jl`.

Primary outputs:
- `results/06-pairplot-primordial-run-run.pdf`
- `results/06-pairplot-primordial-run-run-forecast.pdf`
- `results/06-pairplot-compressed.pdf`
- `results/06-pairplot-compressed-fullrange.pdf`
- `results/06-pairplot-compressed-fullrange-comparison.pdf`
- `results/06-pairplot-primordial-compressed-comparison.pdf`
- `results/06-example-ps-run-run.pdf`
- `results/06-run-run-corr.pdf`, `results/06-run-run-pca.pdf`
- `results/06-compressed-corr.pdf`, `results/06-compressed-pca.pdf`

### `07-dm-compressed-constraints.jl`

Repeats the dark-matter suppression scan from `03-analysis-dm-models.jl` using the compressed Fisher matrix from `04-analysis-running.jl` instead of the full likelihood, and compares the resulting exclusion limits against the EFT-based result. It also produces grid contours comparing the EFT, compressed, and Gaussian-compressed constraints.

Primary outputs:
- `results/07-delta-profile-compressed-comparison.pdf`
- `results/07-grid-contours.pdf`

### `08-dm-models-gridscans.jl`

Generates shifted mock datasets for two dark-matter suppression models (`α = 1/2` with WDM-like `β`, `γ` and `δ = 0.7`, `0.8`) and performs profile-likelihood grid scans in the `α`–`δ` and `β`–`γ` planes for each prior scenario, using both current DESI-like and forecast (`scale_mock`) uncertainties. Also stores the log-posterior at the true model parameters as a reference.

Primary outputs:
- `results/08-mock-ps1d-0.7.pdf`, `results/08-mock-ps1d-0.8.pdf`
- `results/08-dm-mock-scan.jld2` (not tracked in git because of its size)
- `results/08-truth-lp.jld2`

### `09-figures-dm-models-gridscans.jl`

Plots the grid scans from `08-dm-models-gridscans.jl` as Δχ² contours relative to the truth reference, and extracts the profiled 1σ intervals for the moderate and aggressive scenarios. Requires `results/08-dm-mock-scan.jld2`, so `08-dm-models-gridscans.jl` must be run first.

Primary outputs:
- `results/09-profiled-intervals-moderate.txt`, `results/09-profiled-intervals-aggressive.txt`
- `results/09-dm-mock-scan-αδ=<δ>-<j>.pdf`, `results/09-dm-mock-scan-βγ-δ=<δ>-<j>.pdf` (per model `δ` and dataset `j`: 1 = current, 2 = forecast)
- `results/09-dm-mock-scan-combined-δ=<δ>.pdf`
