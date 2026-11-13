# %% Setup
@info "Running analysis for modified primordial power spectra..."
include("00-setup.jl")

# %% Load mock data with appropriate data cuts
@info "Loading mock data..."
data_mock, fluxinput = load_data(:MOCK, zs, datadir = datadir; k_cuts = (q_min, q_max))
data_mock_forecast = scale_mock(data_mock)

# %% Extract transfer function
@info "Extracting transfer function from linear power spectrum..."
transfer_square = CLASS.get_matter_transfer_square(collect(kslin), Aₛ, nₛ; cl = cl)

# %% Compute Fisher matrix w/ running
@info "Computing Fisher matrix w/ running..."
m_run = model_flux𝐏(data_mock; model_1D𝐏 = model_1D𝐏(model_lin𝐏_ΛαβCDM(transfer_square), lrm)) | (; βₛ = 0.0)
params_run = merge((; Aₛ1e9 = Aₛ * 1.0e9, nₛ = nₛ, αₛ = αₛ), generate_model_params(fluxinput))
F_run = fishermatrix(m_run, params_run)

@info "Saving to $(joinpath(resultdir, "04-fisher-run.jld2"))..."
@save joinpath(resultdir, "04-fisher-run.jld2") F = F_run params = params_run

# %% Compute Fisher matrix w/ running of running
@info "Computing Fisher matrix w/ running of running..."
m_run_run = model_flux𝐏(data_mock; model_1D𝐏 = model_1D𝐏(model_lin𝐏_ΛαβCDM(transfer_square), lrm))
params_run_run = merge((; Aₛ1e9 = Aₛ * 1.0e9, nₛ = nₛ, αₛ = αₛ, βₛ = βₛ), generate_model_params(fluxinput))
F_run_run = fishermatrix(m_run_run, params_run_run)

@info "Saving to $(joinpath(resultdir, "04-fisher-run-run.jld2"))..."
@save joinpath(resultdir, "04-fisher-run-run.jld2") F = F_run_run params = params_run_run

# %% Compute Fisher matrix w/ running of running for the forecast
@info "Computing Fisher matrix w/ running of running for forecast..."
m_run_run_forecast = model_flux𝐏(data_mock_forecast; model_1D𝐏 = model_1D𝐏(model_lin𝐏_ΛαβCDM(transfer_square), lrm))
F_run_run_forecast = fishermatrix(m_run_run_forecast, params_run_run)
@info "Saving to $(joinpath(resultdir, "04-fisher-run-run-forecast.jld2"))..."
@save joinpath(resultdir, "04-fisher-run-run-forecast.jld2") F = F_run_run_forecast params = params_run_run

# %% Compute Fisher matrix w/o running in compressed parameters
@info "Computing Fisher matrix in compressed parameters..."
fiducial_compressed = extract_compressed_parameters(pslin, lrm)
fiducial_params = (; Aₛ, nₛ, αₛ, Δ2star = fiducial_compressed[1], nstar = fiducial_compressed[2], αstar = fiducial_compressed[3])
params_compressed = merge((; δΔ2star = 0.0, δnstar = 0.0), generate_model_params(fluxinput))

# No running included in the compressed parameters, so we fix δαstar = 0.0
m_compressed = fix(model_flux𝐏(data_mock; model_1D𝐏 = model_1D𝐏(model_lin𝐏_compressed(transfer_square, lrm, fiducial_params), lrm)), (; δαstar = 0.0))
F_compressed = fishermatrix(m_compressed, params_compressed)
@info "Saving to $(joinpath(resultdir, "04-fisher-compressed.jld2"))..."
@save joinpath(resultdir, "04-fisher-compressed.jld2") F = F_compressed params = params_compressed

# %% Compute Fisher matrix in compressed parameters with curvature
@info "Computing Fisher matrix in compressed parameters with curvature..."
params_compressed_curvature = merge((; δΔ2star = 0.0, δnstar = 0.0, δαstar = 0.0), generate_model_params(fluxinput))
m_compressed_curvature = model_flux𝐏(data_mock; model_1D𝐏 = model_1D𝐏(model_lin𝐏_compressed(transfer_square, lrm, fiducial_params), lrm))
F_compressed_curvature = fishermatrix(m_compressed_curvature, params_compressed_curvature)
@info "Saving to $(joinpath(resultdir, "04-fisher-compressed-curvature.jld2"))..."
@save joinpath(resultdir, "04-fisher-compressed-curvature.jld2") F = F_compressed_curvature params = params_compressed_curvature

# %% Full DESI range for validation plots
@info "Computing Fisher matrix for the full range in compressed parameters..."
zs_fr = [2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.2]
growth_fr = CLASS.growth_CLASS(zs_fr, cl = cl)
Hs_fr = CLASS.H_CLASS(zs_fr, cl = cl)
lrm_fr = LymanRedshiftMapping(zs_fr, Hs_fr, growth_fr, h)
data_mock_fr, fluxinput_fr = load_data(:MOCK, zs_fr, datadir = datadir; k_cuts = (q_min, Inf))

m_compressed_fr = fix(model_flux𝐏(data_mock_fr; model_1D𝐏 = model_1D𝐏(model_lin𝐏_compressed(transfer_square, lrm_fr, fiducial_params), lrm_fr)), (; δαstar = 0.0))
F_compressed_fr = fishermatrix(m_compressed_fr, params_compressed)
@info "Saving to $(joinpath(resultdir, "04-fisher-compressed-fullrange.jld2"))..."
@save joinpath(resultdir, "04-fisher-compressed-fullrange.jld2") F = F_compressed_fr params = params_compressed
