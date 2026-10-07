# %% Imports
# Data loading
using DataFrames
using DataInterpolations
using DelimitedFiles
using FITSIO
using JLD2
using LinearAlgebra
using PDMats
using CSV
using ArraysOfArrays
# Plotting
using LaTeXStrings
using MathTeXEngine
using CairoMakie
using PairPlots
# Statistics
using Turing
using FlexiChains
using OptimizationOptimJL
using StatsBase
using Distributions
using NamedTupleTools
# Calculations
using ComponentArrays
using ForwardDiff
using OhMyThreads
using ProgressMeter
using MultiThreadedCaches

# %% Include
include("../src/CosmoCore.jl")
using .CosmoCore
include("../src/CLASS.jl")
include("../src/LyaTopEFT.jl")

# %% Data loading
"""
    load_data(source::Symbol, zs::Vector; datadir = joinpath(@__DIR__, "data"), kwargs...)

Loads the data for the given source and redshift range.
"""
function load_data(source::Symbol, zs::Vector; datadir = joinpath(@__DIR__, "data"), kwargs...)
    if source == :DESI
        return _load_DESI_DR1_QMLE(zs, datadir; kwargs...)
    elseif source == :SHERWOOD
        return _load_SHERWOOD(zs, datadir; kwargs...)
    elseif source == :MOCK
        return _load_MOCK(zs, datadir; kwargs...)
    else
        error("Unknown data source: $source")
    end
end

function _load_DESI_DR1_QMLE(
        zs, datadir;
        highsnr = true,
        k_cuts = (1.0e-3, 2.0e-2)
    )
    desidir = joinpath(datadir, "DESI-DR1-QMLE")

    filename = if highsnr
        "desi_y1_snr3_p1d_sb1subt_qmle_power_estimate_contcorr_v3.fits"
    else
        "desi_y1_baseline_p1d_sb1subt_qmle_power_estimate_contcorr_v3.fits"
    end
    f = FITS(joinpath(desidir, filename), "r")

    data = DataFrame(f[2])
    cov = read(f[4])

    # Redshift mask
    redshift_cut = in.(data.Z, Ref(zs))

    # Apply k cuts: k > 1e-3 and k < 0.5π/Rz
    # Rz = c * Δλ_DESI / ((1+z) * λ_Lyα), with Δλ_DESI = 0.8 Å, λ_Lyα = 1216 Å
    c_kms = 2.998e5    # km/s
    Δλ_DESI = 0.8      # Å
    λ_Lyα = 1216.0     # Å
    k_upper = min.(last(k_cuts), [0.5π * (1 + z) * λ_Lyα / (c_kms * Δλ_DESI) for z in data[:, :Z]])
    k_lower = first(k_cuts)
    k_cut = (data[:, :K] .> k_lower) .& (data[:, :K] .< k_upper)

    full_mask = redshift_cut .& k_cut

    z_col = data[full_mask, :Z]
    parts = [count(==(z), z_col) for z in zs]

    qs = partitioned(data[full_mask, :K], parts)
    P = partitioned(data[full_mask, :PLYA], parts)
    P_vec = vecflattened(P) # Pre-calculate vectorial form to match Σ
    σ = partitioned(data[full_mask, :E_PK], parts)
    Σ = PDMat(Symmetric(cov[full_mask, full_mask])) # Pre-calculate decomposition

    return (; zs, qs, P, P_vec, σ, Σ)
end

function _load_SHERWOOD(zs, datadir; k_cuts = (1.0e-3, 1.0e-1))
    path = joinpath(datadir, "SHERWOOD")

    qs = nothing
    P = nothing
    σ = nothing

    for (i, z) in enumerate(zs)
        file = joinpath(path, "P1D_z$(round(z; sigdigits = 2))_with_errors.dat")
        data = readdlm(file)
        if qs isa Nothing
            qs = zeros(size(data, 1), length(zs))
            P = zeros(size(data, 1), length(zs))
            σ = zeros(size(data, 1), length(zs))
        end
        qs[:, i] = data[:, 1]
        P[:, i] = data[:, 2]
        σ[:, i] = data[:, 3]
    end

    mask = (qs .> k_cuts[1]) .& (qs .< k_cuts[2])
    parts = eachcol(mask) .|> count

    # Build ragged arrays per redshift
    qs_cut = partitioned(qs[mask], parts)
    P_cut = partitioned(P[mask], parts)
    σ_cut = partitioned(σ[mask], parts)

    Σ = Diagonal(vecflattened(σ_cut) .^ 2)

    return (; zs, qs = qs_cut, P = P_cut, P_vec = vecflattened(P_cut), σ = σ_cut, Σ)
end

function _load_MOCK(zs, datadir; k_cuts = (1.0e-3, 2.8e-2), gaussian = false)
    path = joinpath(datadir, "MOCK")
    file = joinpath(path, "mock_lcdm.jld2")

    @info "Loading MOCK data from $(joinpath(path, file))"

    fh = jldopen(joinpath(path, file), "r")
    df = fh["df"]
    cov = fh["cov"]
    mask = in.(df.z, Ref(zs)) .& (k_cuts[1] .<= df.k) .& (df.k .<= k_cuts[2])

    parts = [count(==(z), df[mask, :z]) for z in zs]

    P = partitioned(df[mask, :P], parts)
    qs = partitioned(df[mask, :k], parts)
    σ = partitioned(df[mask, :σ], parts)

    Σ = (gaussian) ?
        Diagonal(vecflattened(σ) .^ 2) :
        PDMat(cov[mask, mask])

    return (; zs, qs = qs, P = P, P_vec = vecflattened(P), σ = σ, Σ), fh["params"], fh["params_bias"], fh["params_metals"], fh["params_hcd"]
end

# %% Defaults

"""
    get_paths(basepath; datapath = basepath)

Returns the paths for the results and data directories.
"""
function get_paths(basepath; datapath = basepath)
    resultdir = joinpath(basepath, "results")
    isdir(resultdir) || mkdir(resultdir)

    datadir = joinpath(datapath, "data")
    return resultdir, datadir
end

"""
    set_plot_defaults()

Sets the default plot settings for the paper.
"""
function set_plot_defaults()
    CairoMakie.activate!(type = "svg")
    set_texfont_family!(FontFamily("NewComputerModern"))
    return set_theme!(
        merge(theme_latexfonts(), Theme(; palette = (color = Makie.categorical_colors(:batlowS, 10),), Band = (cycle = [:color],)));
        CairoMakie = (; px_per_unit = 3)
    )
end

scenario_attrs = (;
    conservative = (; color = Makie.ColorSchemes.batlowS[1], linestyle = :solid),
    moderate = (; color = Makie.ColorSchemes.batlowS[7], linestyle = :dash),
    aggressive = (; color = Makie.ColorSchemes.batlowS[4], linestyle = :dot),
    planck = (; color = :red, linestyle = :solid),
)

# %% Helpers
# Log-space parameterization used for sampling/Fisher: the sampled parameters
# are log_* with * := exp(log_*) (see LyαTopEFT.prior_nuissance). This covers
# the amplitudes f_*, damping scales k_* and ratios r_* (arXiv:2601.21432).
const LOG_KEYS = (
    :f_SiIII, :f_SiII, :f_SiII_SiII,
    :k_SiIII, :k_SiII, :k_SiII_SiII,
    :r_SiIIa, :r_SiII_SiIII,
    :f_HCD_LLS, :f_HCD_subDLA, :f_HCD_smallDLA, :f_HCD_largeDLA,
)
function to_log_params(nt)
    ks = Tuple(k in LOG_KEYS ? Symbol("log_", k) : k for k in keys(nt))
    vs = Tuple(k in LOG_KEYS ? log(v) : v for (k, v) in pairs(nt))
    return NamedTuple{ks}(vs)
end

"""
    fisher_computation(model, params, suffix)

Computes the Fisher information matrix, covariance, and correlation for the given model and parameters.
"""
function fisher_computation(model, params, suffix)
    function f_loglik(θ)
        return loglikelihood(model, NamedTuple(θ))
    end
    params_flat = ComponentVector(params)

    # Fisher matrix computation
    F_raw = -ForwardDiff.hessian(f_loglik, params_flat)
    F_reg = nearest_pd(F_raw; δ = 1.0e-6, logging = true)
    FIM = ComponentMatrix(F_reg, ComponentArrays.getaxes(params_flat)[1], ComponentArrays.getaxes(params_flat)[1])

    # Invert to get the covariance and correlation
    C = ComponentMatrix(inv(FIM), ComponentArrays.getaxes(params_flat)[1], ComponentArrays.getaxes(params_flat)[1])
    σ = ComponentVector(sqrt.(diag(C)), ComponentArrays.getaxes(params_flat)[1])
    corr = ComponentMatrix(C ./ σ ./ σ', ComponentArrays.getaxes(params_flat)[1], ComponentArrays.getaxes(params_flat)[1])

    # Save results
    jldsave(joinpath(resultdir, "FIM-$suffix.jld2"); FIM, C, σ, corr)

    return FIM, C, σ, corr
end

"""
The nearest positive definite matrix in the Frobenius norm, see [Nick Highams Blog](https://nhigham.com/2021/01/26/what-is-the-nearest-positive-semidefinite-matrix/)
"""
function nearest_pd(C::AbstractMatrix; δ = 0.0, logging = false)
    # Eigendecompose, clamp negative eigenvalues to δ
    λ, V = eigen(Symmetric(C))
    λ_clamped = max.(λ, δ)
    if logging
        clamped_count = count(λ .< δ)
        if clamped_count > 0
            @info "FIM Eigenvalues Clamped" count = clamped_count min_λ = minimum(λ) threshold = δ
        end
    end
    return Symmetric(V * Diagonal(λ_clamped) * V')
end

"""
    sample_from_fisher(θs, Fs; F_prior=nothing, vars=())

Sample from a Fisher matrix using a multivariate normal distribution.
Includes optional prior and variable selection.
"""
function sample_from_fisher(θs, Fs, n_samples = 100_000; F_prior = nothing, vars = ())
    if F_prior !== nothing
        Fs += F_prior
    end

    Cs = ComponentArray(inv(Fs), ComponentArrays.getaxes(Fs))[vars, vars]
    dist = MvNormal(Vector(θs[vars]), Symmetric(Cs))
    samples = rand(dist, n_samples)'
    return DataFrame(samples, ComponentArrays.labels(θs[vars]))
end

"""
    corr_from_fisher(Fs; F_prior=nothing, vars=())

Compute the correlation matrix from a Fisher matrix.
Includes optional prior and variable selection.
"""
function corr_from_fisher(Fs; F_prior = nothing)
    if F_prior !== nothing
        Fs += F_prior
    end

    Cs = ComponentArray(inv(Fs), ComponentArrays.getaxes(Fs))
    σs = sqrt.(diag(Cs))
    corr = Cs ./ σs ./ σs'
    return corr
end

"""
    sample_from_cov(θs, Cs; vars=())

Sample from a covariance matrix using a multivariate normal distribution.
"""
function sample_from_cov(θs, Cs, n_samples = 100_000; vars = ())
    Cs = Cs[vars, vars]
    dist = MvNormal(Vector(θs[vars]), Symmetric(Cs))
    samples = rand(dist, n_samples)'
    return DataFrame(samples, ComponentArrays.labels(θs[vars]))
end

"""
    sample_from_planck(run_run = false)

Sample from the Planck covariance matrix.
"""
function sample_from_planck(θ, run_run = false)
    planck_covfile, planck_likfile = if run_run
        planck_path = normpath(
            joinpath(
                @__DIR__, "..", "external", "planck-chains",
                "COM_CosmoParams_fullGrid_R3.01", "base_nrun_nrunrun", "plikHM_TTTEEE_lowl_lowE", "dist"
            )
        )
        joinpath(planck_path, "base_nrun_nrunrun_plikHM_TTTEEE_lowl_lowE.covmat"), joinpath(planck_path, "base_nrun_nrunrun_plikHM_TTTEEE_lowl_lowE.likestats")
    else
        planck_path = normpath(
            joinpath(
                @__DIR__, "..", "external", "planck-chains",
                "COM_CosmoParams_fullGrid_R3.01", "base_nrun", "plikHM_TTTEEE_lowl_lowE", "dist"
            )
        )
        joinpath(planck_path, "base_nrun_plikHM_TTTEEE_lowl_lowE.covmat"), joinpath(planck_path, "base_nrun_plikHM_TTTEEE_lowl_lowE.likestats")
    end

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
            skipto = run_run ? 6 : 7, header = run_run ? 5 : 6,
            delim = " ", ignorerepeated = true,
            on_error = :collect,
        )
    )
    planck_bf = ComponentVector(planck_lik[!, :bestfit], ComponentArrays.Axis(Symbol.(planck_lik[!, :parameter])))

    df_planck = if run_run
        sample_from_cov(planck_bf, planck_cov; vars = (:logA, :ns, :nrun, :nrunrun))
    else
        sample_from_cov(planck_bf, planck_cov; vars = (:logA, :ns, :nrun))
    end
    # Convert logA to Aₛ1e9
    df_planck[!, :Aₛ1e9] = exp.(df_planck[!, :logA]) * 1.0e-1
    # Rename columns
    df_planck[!, :nₛ] = df_planck[!, :ns]
    df_planck[!, :αₛ] = df_planck[!, :nrun]
    if run_run
        df_planck[!, :βₛ] = df_planck[!, :nrunrun]
    end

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
    transfer_square_planck = CLASS.get_matter_transfer_square(collect(kslin), planck_bf["A*"], planck_bf[:ns]; cl = cl_planck)

    # Compute the mean sample
    planck_bf[:logA] = log(θ[:Aₛ1e9] * 1.0e1)
    planck_bf[:ns] = θ[:nₛ]
    planck_bf[:nrun] = θ[:αₛ]
    if run_run
        planck_bf[:nrunrun] = θ[:βₛ]
    end
    pslin_bf = LyαTopEFT.pslin_ΛαβCDM(transfer_square_planck, collect(kslin), θ[:Aₛ1e9] * 1.0e-9, θ[:nₛ], θ[:αₛ], run_run ? θ[:βₛ] : zero(Float64))
    comp_bf = LyαTopEFT.extract_compressed_parameters(pslin_bf, zs, D₊s_planck, velocity_conversion_planck)

    samples = if run_run
        sample_from_cov(planck_bf, planck_cov; vars = (:logA, :ns, :nrun, :nrunrun))
    else
        sample_from_cov(planck_bf, planck_cov; vars = (:logA, :ns, :nrun))
    end
    df = DataFrame(
        :Δ2star => Float64[], :nstar => Float64[], :αstar => Float64[],
        :δΔ2star => Float64[], :δnstar => Float64[], :δαstar => Float64[],
        :Aₛ1e9 => Float64[], :nₛ => Float64[], :αₛ => Float64[], :βₛ => Float64[],
    )
    for sample in eachrow(samples)
        _Aₛ1e9 = exp(sample.logA) * 1.0e-1
        _nₛ = sample.ns
        _αₛ = sample.nrun
        _βₛ = run_run ? sample.nrunrun : zero(Float64)
        _pslin = LyαTopEFT.pslin_ΛαβCDM(transfer_square_planck, collect(kslin), _Aₛ1e9, _nₛ, _αₛ, _βₛ)

        fid_compressed = LyαTopEFT.extract_compressed_parameters(_pslin, zs, D₊s_planck, velocity_conversion_planck)
        push!(
            df, [
                fid_compressed[1], fid_compressed[2], fid_compressed[3],
                fid_compressed[1] - comp_bf[1], fid_compressed[2] - comp_bf[2], fid_compressed[3] - comp_bf[3],
                _Aₛ1e9, _nₛ, _αₛ, _βₛ,
            ]
        )
    end

    return df
end

"""
    sim_based_prior(sim_fit; fraction = 0.20, σ_floor = 0.01)

Get the prior distribution from a simulation fit
"""
function sim_based_prior(sim_fit; fraction = 0.2, σ_floor = 0.01)
    return NamedTuple{keys(sim_fit)}(
        Normal(v, max(fraction * abs(v), σ_floor)) for v in values(sim_fit)
    )
end

function prior_to_fisher!(F::ComponentMatrix, prior::NamedTuple)
    for out in keys(first(ComponentArrays.getaxes(F)))
        if F[out, out] isa Number
            continue
        end
        for inn in keys(first(ComponentArrays.getaxes(F[out, out])))
            if prior[out][inn] isa Normal
                view(F, out, out)[inn, inn] = 1 / var(prior[out][inn])
            end
        end
    end
    return F
end

function prior_from_scenario(scenario::Symbol, fit)
    default = LyαTopEFT.default_prior()
    prior = if scenario == :conservative
        (;
            bias = (;),
            nuissance = (;
                log_f_HCD_LLS = Normal(fit[:nuissance][:log_f_HCD_LLS], abs(support(default[:nuissance][:log_f_HCD_LLS]).ub - fit[:nuissance][:log_f_HCD_LLS])),
                log_f_HCD_subDLA = Normal(fit[:nuissance][:log_f_HCD_subDLA], abs(support(default[:nuissance][:log_f_HCD_subDLA]).ub - fit[:nuissance][:log_f_HCD_subDLA])),
                log_f_HCD_smallDLA = Normal(fit[:nuissance][:log_f_HCD_smallDLA], abs(support(default[:nuissance][:log_f_HCD_smallDLA]).ub - fit[:nuissance][:log_f_HCD_smallDLA])),
                log_f_HCD_largeDLA = Normal(fit[:nuissance][:log_f_HCD_largeDLA], abs(support(default[:nuissance][:log_f_HCD_largeDLA]).ub - fit[:nuissance][:log_f_HCD_largeDLA])),
            ),
        )
    elseif scenario == :moderate
        (;
            bias = (;
                α_β = Normal(fit[:bias][:α_β], 0.25 * abs(fit[:bias][:α_β])),
                γ_β = Normal(fit[:bias][:γ_β], 0.25 * abs(fit[:bias][:γ_β])),
                α_F = Normal(fit[:bias][:α_F], 0.25 * abs(fit[:bias][:α_F])),
                γ_F = Normal(fit[:bias][:γ_F], 0.25 * abs(fit[:bias][:γ_F])),
                α_ct = Normal(fit[:bias][:α_ct], 0.25 * abs(fit[:bias][:α_ct])),
                γ_ct = Normal(fit[:bias][:γ_ct], 0.25 * abs(fit[:bias][:γ_ct])),
            ),
            nuissance = (;
                log_f_HCD_LLS = Normal(fit[:nuissance][:log_f_HCD_LLS], abs(support(default[:nuissance][:log_f_HCD_LLS]).ub - fit[:nuissance][:log_f_HCD_LLS])),
                log_f_HCD_subDLA = Normal(fit[:nuissance][:log_f_HCD_subDLA], abs(support(default[:nuissance][:log_f_HCD_subDLA]).ub - fit[:nuissance][:log_f_HCD_subDLA])),
                log_f_HCD_smallDLA = Normal(fit[:nuissance][:log_f_HCD_smallDLA], abs(support(default[:nuissance][:log_f_HCD_smallDLA]).ub - fit[:nuissance][:log_f_HCD_smallDLA])),
                log_f_HCD_largeDLA = Normal(fit[:nuissance][:log_f_HCD_largeDLA], abs(support(default[:nuissance][:log_f_HCD_largeDLA]).ub - fit[:nuissance][:log_f_HCD_largeDLA])),
            ),
        )
    elseif scenario == :aggressive
        (;
            bias = (;
                α_β = Normal(fit[:bias][:α_β], 0.25 * abs(fit[:bias][:α_β])),
                γ_β = Normal(fit[:bias][:γ_β], 0.25 * abs(fit[:bias][:γ_β])),
                α_F = Normal(fit[:bias][:α_F], 0.25 * abs(fit[:bias][:α_F])),
                γ_F = Normal(fit[:bias][:γ_F], 0.25 * abs(fit[:bias][:γ_F])),
                α_ct = Normal(fit[:bias][:α_ct], 0.25 * abs(fit[:bias][:α_ct])),
                γ_ct = Normal(fit[:bias][:γ_ct], 0.25 * abs(fit[:bias][:γ_ct])),
            ),
            nuissance = (;
                log_f_HCD_LLS = Normal(fit[:nuissance][:log_f_HCD_LLS], 0.35),
                log_f_HCD_subDLA = Normal(fit[:nuissance][:log_f_HCD_subDLA], 1.3),
                log_f_HCD_smallDLA = Normal(fit[:nuissance][:log_f_HCD_smallDLA], 0.2),
                log_f_HCD_largeDLA = Normal(fit[:nuissance][:log_f_HCD_largeDLA], 0.9),
            ),
        )
    end
    return merge_recursive(default, prior)
end

"""
    save_mode_diagnostic(filename, mode_result, data; description = "Best fit summary", include_nuissance = false)

Save a diagnostic summary of the best fit mode to a file.
"""
function save_mode_diagnostic(filename, mode_result, ps1d, data; description = "Best fit summary", include_nuissance = false, F_bar = nothing)
    nuissance_params = include_nuissance ?
        LyαTopEFT.NuissanceParameters(NamedTuple(mode_result.params[@varname(nuissance)])) :
        LyαTopEFT.NuissanceParameters{Float64}()

    opt_args = isnothing(F_bar) ? () : (F_bar = F_bar,)

    ps1d_bf = LyαTopEFT.ps1d_eft(
        Float64, data.qs, data.zs, ps1d;
        bias_params = LyαTopEFT.BiasParameters(NamedTuple(mode_result.params[@varname(bias)])),
        nuissance_params = nuissance_params,
        opt_args...
    )

    χ² = sum(vecflattened(ps1d_bf .- data.P) .^ 2 ./ vecflattened(data.σ) .^ 2)
    dof = sum(length.(data.P)) - length(mode_result.params)

    reduced_χ² = χ² / dof
    p_value = ccdf(Chisq(dof), χ²)

    # %% Save some diagnostics
    open(joinpath(resultdir, filename), "w") do io
        println(io, description)
        println(io, "="^60)
        println(io, "log-likelihood : $(mode_result.lp)")
        println(io, "χ² : $χ²")
        println(io, "reduced χ² : $reduced_χ²")
        println(io, "p-value : $p_value")
        println(io)

        println(io, "--- Best-fit parameters ---")
        show(io, DataFrame(coeftable(mode_result)))
    end
    return
end

# %% Running
set_plot_defaults()
resultdir, datadir = get_paths(joinpath(@__DIR__, ".."))
# Default cosmology
Aₛ = 2.105e-9
nₛ = 0.9665
αₛ = 0.0
βₛ = 0.0
ωCDM = 0.119
ωb = 0.0244
h = 0.6781
# Redshift range
zs = [2.6, 2.8, 3.0, 3.2, 3.4, 3.6]
# zs = [2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.2]
# DM models
βs = [1.2, 2 * 1.2, 4 * 1.2]
γs = [-6, -5 / 1.2, -2]
# Taken from DESI observations
F_bar_desi = DataFrame(
    z = [2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.2],
    F_bar = [0.8147, 0.7905, 0.7639, 0.7306, 0.6851, 0.6347, 0.5804, 0.5317, 0.4812, 0.4297, 0.3775]
)
F_bar = F_bar_desi[in.(F_bar_desi.z, Ref(zs)), :F_bar]

# Cut in velocity space
q_min = 1.0e-3
q_max = 2.8e-2

# Use Gaussian approximation to DESI covariance
gaussian_analysis = false
@info "Gaussian approximation: $(gaussian_analysis)"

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
kslin = collect(logrange(1.0e-3, 1.0e4; length = 1000))
pslin = CLASS.ps_CLASS(kslin; cl = cl)
@info "Linear PS calculated"
@info "Setup complete"
