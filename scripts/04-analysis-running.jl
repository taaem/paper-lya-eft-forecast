# %% Setup
include("00-setup.jl")

# %% Calculate 1D power spectrum
@info "Calculating 1D power spectrum..."
ps1d_raw = LyαTopEFT.solve_oneloop_and_project(pslin, D₊s, velocity_conversion, zs);
@info "1D power spectrum calculated"

# %% Load mock data with appropriate data cuts
@info "Loading mock data..."
data_mock, _, bias_nt, metals_nt, hcd_nt = load_data(:MOCK, zs, datadir = datadir; k_cuts = (q_min, q_max), gaussian = gaussian_analysis)
nuissance_nt = to_log_params(merge(metals_nt, hcd_nt))
@info "Mock data loaded"

# %% Extract transfer function
@info "Extracting transfer function..."
transfer_square = CLASS.get_matter_transfer_square(collect(kslin), Aₛ, nₛ; cl = cl)
@info "Transfer function extracted"

# %% Compute FIM
@info "Computing FIM w/o running..."
m = fix(LyαTopEFT.model_ΛαβCDM(D₊s, velocity_conversion, transfer_square, data_mock; F_bar), (; αₛ = αₛ, βₛ = βₛ))
params_nt = (;
    Aₛ1e9 = Aₛ * 1.0e9,
    nₛ = nₛ,
    nuissance = nuissance_nt,
    bias = bias_nt,
)
FIM, C, σ, corr = fisher_computation(m, params_nt, "Asns-gaussian=$(gaussian_analysis)")
@info "FIM computed and saved"

# %% Compute FIM w/ running
@info "Computing FIM w/ running..."
m_run = fix(LyαTopEFT.model_ΛαβCDM(D₊s, velocity_conversion, transfer_square, data_mock; F_bar), (; βₛ = βₛ))
params_run_nt = (;
    Aₛ1e9 = Aₛ * 1.0e9,
    nₛ = nₛ,
    αₛ = αₛ,
    nuissance = nuissance_nt,
    bias = bias_nt,
)
FIM_run, C_run, σ_run, corr_run = fisher_computation(m_run, params_run_nt, "Asnsαs-gaussian=$(gaussian_analysis)")
@info "FIM computed and saved"

# %% Compute FIM w/ running of running
@info "Computing FIM w/ running of running..."
m_run_of_run = LyαTopEFT.model_ΛαβCDM(D₊s, velocity_conversion, transfer_square, data_mock; F_bar)
params_run_of_run_nt = (;
    Aₛ1e9 = Aₛ * 1.0e9,
    nₛ = nₛ,
    αₛ = αₛ,
    βₛ = βₛ,
    nuissance = nuissance_nt,
    bias = bias_nt,
)
FIM_run_of_run, C_run_of_run, σ_run_of_run, corr_run_of_run = fisher_computation(m_run_of_run, params_run_of_run_nt, "Asnsαsβs-gaussian=$(gaussian_analysis)")
@info "FIM computed and saved"

# %% Compute FIM w/o running in compressed parameters
@info "Computing FIM w/o running in compressed parameters..."
# Calculate fiducial compressed parameters
fid_compressed = LyαTopEFT.extract_compressed_parameters(pslin, zs, D₊s, velocity_conversion)
fiducial_params = (; Aₛ, nₛ, αₛ, Δ2star = fid_compressed[1], nstar = fid_compressed[2], αstar = fid_compressed[3])
params_comp_nt = (;
    δΔ2star = 0.0, δnstar = 0.0,
    nuissance = nuissance_nt,
    bias = bias_nt,
)
m_comp = fix(LyαTopEFT.model_compressed(D₊s, velocity_conversion, transfer_square, data_mock; F_bar, fid_params = fiducial_params), (; δαstar = 0.0))
FIM_comp, C_comp, σ_comp, corr_comp = fisher_computation(m_comp, params_comp_nt, "Δ2starnstar-gaussian=$(gaussian_analysis)")
@info "FIM computed and saved"

# %% Compute FIM w running in compressed parameters
@info "Computing FIM w running in compressed parameters..."

params_comp_run_nt = (;
    δΔ2star = 0.0, δnstar = 0.0, δαstar = 0.0,
    nuissance = nuissance_nt,
    bias = bias_nt,
)
m_comp_run = LyαTopEFT.model_compressed(D₊s, velocity_conversion, transfer_square, data_mock; F_bar, fid_params = fiducial_params)
FIM_comp_run, C_comp_run, σ_comp_run, corr_comp_run = fisher_computation(m_comp_run, params_comp_run_nt, "Δ2starnstarαstar-gaussian=$(gaussian_analysis)")
@info "FIM computed and saved"

# %% Full DESI range
@info "Computing FIM for the full range in compressed parameters..."
zs_fr = [2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.2]
D₊s_fr = CLASS.growth_CLASS(zs_fr, cl = cl)
velocity_conversion_fr = CLASS.get_velocity_conversion(zs_fr, cl = cl)
data_mock_fr, _, _, _, _ = load_data(:MOCK, zs_fr, datadir = datadir; k_cuts = (q_min, Inf), gaussian = gaussian_analysis)
F_bar_fr = F_bar_desi[in.(F_bar_desi.z, Ref(zs_fr)), :F_bar]

m_comp_fr = fix(LyαTopEFT.model_compressed(D₊s_fr, velocity_conversion_fr, transfer_square, data_mock_fr; F_bar = F_bar_fr, fid_params = fiducial_params), (; δαstar = 0.0))
FIM_comp_fr, C_comp_fr, σ_comp_fr, corr_comp_fr = fisher_computation(m_comp_fr, params_comp_nt, "Δ2starnstar-fullrange-gaussian=$(gaussian_analysis)")
@info "FIM computed and saved"
