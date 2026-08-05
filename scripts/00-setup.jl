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
# Plotting
using LaTeXStrings
using MathTeXEngine
using CairoMakie
using PairPlots
# Statistics
using Turing
using OptimizationOptimJL
using StatsBase
using Distributions
# Calculations
using ComponentArrays
using ForwardDiff
using OhMyThreads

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
        highsnr = false,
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

    mask = in.(data.Z, Ref(zs))

    # Apply k cuts: k > 1e-3 and k < 0.5π/Rz
    # Rz = c * Δλ_DESI / ((1+z) * λ_Lyα), with Δλ_DESI = 0.8 Å, λ_Lyα = 1216 Å
    c_kms = 2.998e5    # km/s
    Δλ_DESI = 0.8      # Å
    λ_Lyα = 1216.0     # Å
    k_upper = min.(last(k_cuts), [0.5π * (1 + z) * λ_Lyα / (c_kms * Δλ_DESI) for z in data[mask, :Z]])
    k_lower = first(k_cuts)
    k_cut = (data[mask, :K] .> k_lower) .& (data[mask, :K] .< k_upper)

    full_mask = findall(mask)[k_cut]

    n_z = length(zs)
    n_k = Int(sum(k_cut) / n_z)

    qs = reshape(data[full_mask, :K], n_k, n_z)
    P = reshape(data[full_mask, :PLYA], n_k, n_z)
    P_vec = vec(P) # Pre-calculate vectorial form to match Σ
    σ = reshape(data[full_mask, :E_PK], n_k, n_z)
    Σ = PDMat(Symmetric(cov[full_mask, full_mask])) # Pre-calculate decomposition

    return (; zs, qs, P, P_vec, σ, Σ)
end

function _load_SHERWOOD(zs, datadir; q_cut = (1.0e-3, 1.0e-1))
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

    k_cut = (qs .> q_cut[1]) .& (qs .< q_cut[2])
    n_z = length(zs)
    n_k = sum(k_cut[:, 1])

    # Initialize cut arrays with the correct size
    qs_cut = similar(qs, n_k, n_z)
    P_cut = similar(P, n_k, n_z)
    σ_cut = similar(σ, n_k, n_z)

    # Apply the mask to each redshift slice
    for i in eachindex(zs)
        qs_cut[:, i] = qs[k_cut[:, 1], i]
        P_cut[:, i] = P[k_cut[:, 1], i]
        σ_cut[:, i] = σ[k_cut[:, 1], i]
    end

    Σ = Diagonal(vec(σ_cut) .^ 2)

    return (; zs, qs = qs_cut, P = P_cut, P_vec = vec(P_cut), σ = σ_cut, Σ)
end

function _load_MOCK(zs, datadir; k_cuts = (1.0e-3, 2.8e-2))
    path = joinpath(datadir, "MOCK")
    file = joinpath(path, "mock_lcdm.jld2")

    @info "Loading MOCK data from $(joinpath(path, file))"

    fh = jldopen(joinpath(path, file), "r")
    df = fh["df"]
    cov = fh["cov"]
    mask = in.(df.z, Ref(zs)) .& (k_cuts[1] .<= df.k) .& (df.k .<= k_cuts[2])

    n_z = length(zs)
    n_k = Int(sum(mask) / n_z)

    P = reshape(df[mask, :P], n_k, n_z)
    qs = reshape(df[mask, :k], n_k, n_z)
    σ = reshape(df[mask, :σ], n_k, n_z)

    Σ = PDMat(cov[mask, mask])

    return (; zs, qs = qs, P = P, P_vec = vec(P), σ = σ, Σ), fh["params"], fh["params_bias"], fh["params_metals"], fh["params_hcd"]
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
        theme_latexfonts();
        CairoMakie = (; px_per_unit = 3)
    )
end

# %% Helpers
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
    σ = ComponentVector(sqrt.(diag(C)))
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

# %% Running
set_plot_defaults()
resultdir, datadir = get_paths(joinpath(@__DIR__, ".."))
# Default cosmology
Aₛ = 2.105e-9
nₛ = 0.9665
αₛ = 0.0
ωCDM = 0.119
ωb = 0.0244
h = 0.6781
# DM models
β = 2 * 1.2
γ = -5 / 1.2
# Taken from DESI observations
F_bar_desi = DataFrame(
    z = [2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.2],
    F_bar = [0.8147, 0.7905, 0.7639, 0.7306, 0.6851, 0.6347, 0.5804, 0.5317, 0.4812, 0.4297, 0.3775]
)

@info "Setup complete"
