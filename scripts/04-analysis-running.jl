# %% Setup
include("00-setup.jl")
zs = [2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.2]

# %% Generate linear PS
@info "Calculating linear PS..."
cl = CLASS.get_classy().Class()
cl.set(
    merge(
        CLASS.get_default_CLASS_settings(1.0e4, [0.0]), Dict(
            "omega_cdm" => ωCDM,
            "omega_b" => ωb,
            "h" => h,
            "A_s" => Aₛ,
            "n_s" => nₛ,
        )
    )
)
cl.compute()

velocity_conversion = CLASS.get_velocity_conversion(zs, cl = cl)
D₊s = CLASS.growth_CLASS(zs, cl = cl)
pslin = CLASS.load_or_generate_ps(resultdir, cl = cl)
kslin = logrange(minimum(pslin.t), maximum(pslin.t), 1000)
@info "Linear PS calculated"

# %% Calculate 1D power spectrum
@info "Calculating 1D power spectrum..."
ps1d_raw = LyαTopEFT.solve_oneloop_and_project(pslin, D₊s, velocity_conversion, zs);
@info "1D power spectrum calculated"

# %% Load mock data with appropriate data cuts
@info "Loading mock data..."
q_min = 1.0e-3
q_max = 2.8e-2
F_bar = F_bar_desi[in.(F_bar_desi.z, Ref(zs)), :F_bar]

data_mock, _, bias_nt, metals_nt, hcd_nt = load_data(:MOCK, zs, datadir = datadir; k_cuts = (q_min, q_max))
@info "Mock data loaded"

# %% Extract transfer function
@info "Extracting transfer function..."
transfer_square = CLASS.get_matter_transfer_square(collect(kslin), Aₛ, nₛ; cl = cl)
@info "Transfer function extracted"

# %% Compute FIM
@info "Computing FIM w/o running..."
m = fix(LyαTopEFT.model_ΛCDM(D₊s, velocity_conversion, transfer_square, data_mock; F_bar), (; αₛ = αₛ))
params_nt = (;
    Aₛ1e9 = Aₛ * 1.0e9,
    nₛ = nₛ,
    nuissance = merge(metals_nt, hcd_nt),
    bias = bias_nt,
)
FIM, C, σ, corr = fisher_computation(m, params_nt, "Asns")
@info "FIM computed and saved"

# %% Compute FIM w/ running
@info "Computing FIM w/ running..."
m_run = LyαTopEFT.model_ΛCDM(D₊s, velocity_conversion, transfer_square, data_mock; F_bar)
params_run_nt = (;
    Aₛ1e9 = Aₛ * 1.0e9,
    nₛ = nₛ,
    αₛ = αₛ,
    nuissance = merge(metals_nt, hcd_nt),
    bias = bias_nt,
)
FIM_run, C_run, σ_run, corr_run = fisher_computation(m_run, params_run_nt, "Asnsαs")
@info "FIM computed and saved"

# %% Compute FIM w/o running in compressed parameters
@info "Computing FIM w/o running in compressed parameters..."
# Calculate fiducial compressed parameters
fid_compressed = LyαTopEFT.extract_compressed_parameters(pslin, zs, D₊s, velocity_conversion)
fiducial_params = (; Aₛ, nₛ, αₛ, Δ2star = fid_compressed[1], nstar = fid_compressed[2], αstar = fid_compressed[3])
params_comp_nt = (;
    δΔ2star = 0.0, δnstar = 0.0,
    nuissance = merge(metals_nt, hcd_nt),
    bias = bias_nt,
)
m_comp = fix(LyαTopEFT.model_compressed(D₊s, velocity_conversion, transfer_square, data_mock; F_bar, fid_params = fiducial_params), (; δαstar = 0.0))
FIM_comp, C_comp, σ_comp, corr_comp = fisher_computation(m_comp, params_comp_nt, "Δ2starnstar")
@info "FIM computed and saved"

# %% Compute FIM w running in compressed parameters
@info "Computing FIM w running in compressed parameters..."

params_comp_run_nt = (;
    δΔ2star = 0.0, δnstar = 0.0, δαstar = 0.0,
    nuissance = merge(metals_nt, hcd_nt),
    bias = bias_nt,
)
m_comp_run = LyαTopEFT.model_compressed(D₊s, velocity_conversion, transfer_square, data_mock; F_bar, fid_params = fiducial_params)
FIM_comp_run, C_comp_run, σ_comp_run, corr_comp_run = fisher_computation(m_comp_run, params_comp_run_nt, "Δ2starnstarαstar")
@info "FIM computed and saved"

# %% Calculate compressed covariance matrix for Planck
@info "Calculating compressed covariance matrix for Planck..."
let
    planck_path = normpath(
        joinpath(
            @__DIR__, "..", "external", "planck-chains",
            "COM_CosmoParams_fullGrid_R3.01", "base_nrun", "plikHM_TTTEEE_lowl_lowE", "dist"
        )
    )
    planck_covfile = joinpath(planck_path, "base_nrun_plikHM_TTTEEE_lowl_lowE.covmat")
    planck_likfile = joinpath(planck_path, "base_nrun_plikHM_TTTEEE_lowl_lowE.likestats")
    isfile(planck_covfile) || error("Missing Planck covariance file at $planck_covfile")
    isfile(planck_likfile) || error("Missing Planck likelihood file at $planck_likfile")
    # Read covariance
    header = open(planck_covfile) do io
        readline(io)
    end
    names = split(strip(replace(header, "#" => "")))
    planck_cov = ComponentMatrix(
        readdlm(planck_covfile; comments = true),
        ComponentArrays.Axis(Symbol.(names)),
        ComponentArrays.Axis(Symbol.(names))
    )
    # Read the best-fit parameters
    planck_lik = DataFrame(
        CSV.File(
            planck_likfile;
            skipto = 7, header = 6,
            delim = " ", ignorerepeated = true,
            types = [String, Float64, Float64, Float64, Float64, Float64, String, String, String]
        )
    )
    planck_bf = ComponentVector(planck_lik[!, :bestfit], ComponentArrays.Axis(Symbol.(planck_lik[!, :parameter])))

    df_planck = sample_from_cov(planck_bf, planck_cov; vars = (:logA, :ns, :nrun))
    # Convert logA to Aₛ1e9
    df_planck[!, :Aₛ1e9] = exp.(df_planck[!, :logA]) * 1.0e-1
    # Rename columns
    df_planck[!, :nₛ] = df_planck[!, :ns]
    df_planck[!, :αₛ] = df_planck[!, :nrun]

    cl_planck = CLASS.get_classy().Class()
    cl_planck.set(
        merge(
            CLASS.get_default_CLASS_settings(1.0e4, [0.0]), Dict(
                "omega_cdm" => planck_bf[:omegach2],
                "omega_b" => planck_bf[:omegabh2],
                "H0" => planck_bf["H0*"],
                "ln_A_s_1e10" => planck_bf[:logA],
                "n_s" => planck_bf[:ns],
                "alpha_s" => planck_bf[:nrun],
            )
        )
    )
    cl_planck.compute()

    velocity_conversion_planck = CLASS.get_velocity_conversion(zs, cl = cl_planck)
    D₊s_planck = CLASS.growth_CLASS(zs, cl = cl_planck)
    transfer_square_planck = CLASS.get_matter_transfer_square(collect(kslin), planck_bf["A*"], planck_bf[:ns], planck_bf[:nrun]; cl = cl_planck)
    pslin_bf = LyαTopEFT.pslin_ΛCDM(transfer_square_planck, collect(kslin), planck_bf["A*"], planck_bf[:ns], planck_bf[:nrun])
    comp_bf = LyαTopEFT.extract_compressed_parameters(pslin_bf, zs, D₊s_planck, velocity_conversion_planck)

    samples = sample_from_cov(planck_bf, planck_cov; vars = (:logA, :ns, :nrun))
    df = DataFrame(
        :Δ2star => Float64[], :nstar => Float64[], :αstar => Float64[],
        :δΔ2star => Float64[], :δnstar => Float64[], :δαstar => Float64[],
        :Aₛ1e9 => Float64[], :nₛ => Float64[], :αₛ => Float64[]
    )
    for sample in eachrow(samples)
        _Aₛ1e9 = exp(sample.logA) * 1.0e-1
        _nₛ = sample.ns
        _αₛ = sample.nrun
        _pslin = LyαTopEFT.pslin_ΛCDM(transfer_square_planck, collect(kslin), _Aₛ1e9, _nₛ, _αₛ)

        fid_compressed = LyαTopEFT.extract_compressed_parameters(_pslin, zs, D₊s_planck, velocity_conversion_planck)
        push!(
            df, [
                fid_compressed[1], fid_compressed[2], fid_compressed[3],
                fid_compressed[1] - comp_bf[1], fid_compressed[2] - comp_bf[2], fid_compressed[3] - comp_bf[3],
                _Aₛ1e9, _nₛ, _αₛ,
            ]
        )
    end

    jldsave(joinpath(resultdir, "04-planck-samples.jld2"); samples = df)
end
@info "Planck samples saved"
