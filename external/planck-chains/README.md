# Planck Chains

This directory is the expected local location for the external Planck chain products used by the Planck-comparison helpers in `scripts/00-setup.jl` (e.g. `sample_from_planck`).

The repository does not redistribute those files. Download the required Planck products separately and place them here while preserving the upstream directory structure expected by the script, for example:

`COM_CosmoParams_fullGrid_R3.01/base_nrun/plikHM_TTTEEE_lowl_lowE/dist/`

The actual chain files are gitignored.
