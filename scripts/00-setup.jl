# %% Imports
# Data loading
using DataFrames
using DelimitedFiles
using FITSIO
using JLD2
using LinearAlgebra
using PDMats
using CSV
using ArraysOfArrays
# Plotting
# using TeXLayout
using MathTeXEngine
# set_default_font_family!(:new_cm)
using LaTeXStrings
using CairoMakie
using PairPlots
using Colors
using Printf
using ImageFiltering
# Statistics
using Turing
using FlexiChains
using StatsBase
using Distributions
# Calculations
using ComponentArrays
using CurveFit
using FastInterpolations
using Roots
using Optimization, OptimizationOptimJL
import DifferentiationInterface as DI
# Main package
using Revise
using LoopsInTheForest

# %% Include
include("../modules/CLASS.jl")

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

"""
    get_F̄s(zs)

Returns the mean flux values for the given redshifts.
The mean flux values are computed using the power-law evolution from arXiv:2405.06743.
"""
function _get_F̄s(zs)
    τeff = LoopsInTheForest.PowerLawEvolution(0.00246, 3.62, 0.0).(zs) # from 2405.06743
    return exp.(-τeff)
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
    σ = partitioned(data[full_mask, :E_PK], parts)
    Σ = PDMat(Symmetric(cov[full_mask, full_mask])) # Pre-calculate decomposition

    return LymanDataModel(zs, qs, P, σ, Σ, _get_F̄s(zs))
end

function get_DESI_compressed_covariance(; scale = 1.0)
    return scale * Symmetric(
        [
            0.032^2 (-0.1738 * 0.032 * 0.019);
            (-0.1738 * 0.032 * 0.019) 0.019^2
        ]
    )
end

function _load_SHERWOOD(zs, datadir; k_cuts = (1.0e-3, 1.0e-1))
    path = joinpath(datadir, "SHERWOOD")

    tables = map(zs) do z
        file = joinpath(path, "P1D_z$(round(z; sigdigits = 2))_with_errors.dat")
        readdlm(file, Float64)::Matrix{Float64}
    end

    qs = stack(t -> t[:, 1], tables)
    P = stack(t -> t[:, 2], tables)
    σ = stack(t -> t[:, 3], tables)

    mask = (qs .> k_cuts[1]) .& (qs .< k_cuts[2])
    parts = eachcol(mask) .|> count

    # Build ragged arrays per redshift
    qs_cut = partitioned(qs[mask], parts)
    P_cut = partitioned(P[mask], parts)
    σ_cut = partitioned(σ[mask], parts)

    Σ = PDMat(Diagonal(vecflattened(σ_cut) .^ 2))

    # The Sherwood data does not provide mean flux values, so we set them such that ln(̄F) = 1.0 for now.
    return LymanDataModel(zs, qs_cut, P_cut, σ_cut, Σ, fill(0.0, size(zs)))
end

function _load_MOCK(zs, datadir; k_cuts = (1.0e-3, 2.8e-2))
    path = joinpath(datadir, "MOCK")
    file = joinpath(path, "mock_lcdm.jld2")

    @info "Loading MOCK data from $file"
    df, cov, zs_file, meanflux, input = load(file, "df", "cov", "zs", "meanflux", "input")

    F̄s = meanflux[indexin(zs, zs_file)]
    mask = in.(df.z, Ref(zs)) .& (k_cuts[1] .<= df.k) .& (df.k .<= k_cuts[2])

    parts = [count(==(z), df[mask, :z]) for z in zs]

    P = partitioned(df[mask, :P], parts)
    qs = partitioned(df[mask, :k], parts)
    σ = partitioned(df[mask, :σ], parts)

    Σ = PDMat(cov[mask, mask])

    fluxinput = LymanFluxInput(input.𝐏s[indexin(zs, zs_file)], input.bias, input.metals, input.hcds)

    return LymanDataModel(zs, qs, P, σ, Σ, F̄s), fluxinput
end

function scale_mock(data::LymanDataModel, scale = forecast_factor)
    return LymanDataModel(data.zs, data.qs, data.flux𝐏, sqrt(scale) * data.σ, scale * data.Σ, data.F̄s)
end

# %% Turing models

"""
	T_αβγδ(k, α, β, γ, δ)

Transfer function:
```math
T(k) = (1 - δ)\\left[1 + (α k)^β\\right]^γ + δ
```
"""
T_αβγδ(k, α, β, γ, δ) = ((1 - δ) * (1 + (α * k)^β)^γ + δ)

"""
    lin𝐏_αβγδ(lin𝐏, k, α, β, γ, δ)

Modified linear PS:
```math
P_\\mathrm{lin}(k) = P(k) × T^2(k)
```
"""
lin𝐏_αβγδ(lin𝐏, k, α, β, γ, δ) = lin𝐏(k) * T_αβγδ(k, α, β, γ, δ)^2

@model function model_lin𝐏_αβγδ(lin𝐏)
    # Priors on parameters
    α ~ LogUniform(0.09, 10.1)
    β ~ Uniform(0.5, 5.0)
    γ ~ Uniform(-5.0, 0.0)
    δ ~ Uniform(0.0, 1.0)

    ks = logrange(minimum(lin𝐏.x), maximum(lin𝐏.x), 1000)
    lin𝐏_mod = LogLogInterpolation(ks, lin𝐏_αβγδ.(Ref(lin𝐏), ks, α, β, γ, δ); extrap = Extrap(:extend))

    return lin𝐏_mod
end

function extract_compressed_parameters(
        pslin, lrm::LymanRedshiftMapping;
        qₚ = 0.009, zₚ = 3.0, factor_min = 0.5, factor_max = 2.0, deg = 2
    )
    i_z = argmin(abs.(lrm.zs .- zₚ))

    # The range the parameters should be extracted over
    qₚ_min = qₚ * factor_min
    qₚ_max = qₚ * factor_max
    qs = logrange(qₚ_min, qₚ_max, 100)

    # The values are extracted in velocity space
    pslin_kms(q) = lrm.growth_factors[i_z]^2 * lrm.velocity_conversions[i_z]^3 * pslin(lrm.velocity_conversions[i_z] * q)

    # Fit a polynomial to the values in log-log and velocity space
    prob = CurveFitProblem(log.(qs ./ qₚ), log.(pslin_kms.(qs)))
    sol = solve(prob, PolynomialFitAlgorithm(degree = deg))

    # the values are found as the fit coefficients
    Δ2star = exp(sol.u[1]) * qₚ^3 / (2.0 * π^2)
    nstar = sol.u[2]
    αstar = 2.0 * sol.u[3] # factor of 2 taken from https://github.com/igmhub/LaCE/blob/main/lace/cosmo/fit_linP.py
    return Δ2star, nstar, αstar
end

@model function model_lin𝐏_αβγδ_compressed(lin𝐏, y, Σ, lrm::LymanRedshiftMapping)
    # Priors on parameters
    α ~ LogUniform(0.01, 10.0)
    β ~ Uniform(0.5, 5.0)
    γ ~ Uniform(-5.0, 0.0)
    δ ~ Uniform(0.0, 1.0)

    ks = logrange(minimum(lin𝐏.x), maximum(lin𝐏.x), 1000)
    lin𝐏_mod = LogLogInterpolation(ks, lin𝐏_αβγδ.(Ref(lin𝐏), ks, α, β, γ, δ); extrap = Extrap(:extend))

    # Extract the compressed parameters
    compressed_params = extract_compressed_parameters(lin𝐏_mod, lrm)
    Δ2star := compressed_params[1]
    nstar := compressed_params[2]
    αstar := compressed_params[3] # Not included in likelihood

    # Likelihood
    y ~ MvNormal([Δ2star, nstar], Σ)
end

"""
	lin𝐏_ΛCDM( T², ks, Aₛ, nₛ, αₛ = 0.0, βₛ = 0.0; kₚ = 0.05 / 0.6781)

Modified linear PS:
```math
P_\\mathrm{lin}(k) = Aₛ × T(k)^2 × \\left(\\frac{k}{kₚ}\\right)^{nₛ - 1 + 0.5 αₛ \\log(k/kₚ) + 1/6 βₛ \\log^2(k/kₚ)} × 2π^2 / k^3
```
"""
lin𝐏_ΛαβCDM(T², ks, Aₛ, nₛ, αₛ = 0.0, βₛ = 0.0; kₚ = 0.05 / 0.6781) = Aₛ .* T².(ks) .* (ks ./ kₚ) .^ (nₛ .- 1 .+ 0.5 .* αₛ * log.(ks ./ kₚ) .+ 1 ./ 6 .* βₛ * log.(ks ./ kₚ) .^ 2) .* 2 .* π .^ 2 ./ ks .^ 3

@model function model_lin𝐏_ΛαβCDM(T²)
    Aₛ1e9 ~ Uniform(1.0, 3.4)
    nₛ ~ Uniform(0.7, 1.3)
    αₛ ~ Uniform(-0.1, 0.1)
    βₛ ~ Uniform(-0.1, 0.1)

    Aₛ := Aₛ1e9 * 1.0e-9

    ks = logrange(minimum(T².x), maximum(T².x), 1000)
    lin𝐏_mod = LogLogInterpolation(ks, lin𝐏_ΛαβCDM.(Ref(T²), ks, Aₛ, nₛ, αₛ, βₛ); extrap = Extrap(:extend))

    return lin𝐏_mod
end


"""
Convert the compressed parameters to the primordial parameters. Conversion taken from arXiv:2604.09407 [astro-ph.CO].
"""
function compressed_to_primordial(
        compressed_params, δ_compressed_params, fid_params, lrm::LymanRedshiftMapping;
        kₛ = 0.05 / 0.6781, qₚ = 0.009, zₚ = 3.0
    )
    # Convert cutoffs
    i_z = argmin(abs.(lrm.zs .- zₚ))
    kₚ = lrm.velocity_conversions[i_z] * qₚ

    Γ = log(kₚ / kₛ)
    Aₛ = fid_params.Aₛ * exp(log(compressed_params[1] / fid_params.Δ2star) - Γ * δ_compressed_params[2] + 1 / 2 * Γ^2 * δ_compressed_params[3])
    nₛ = fid_params.nₛ + δ_compressed_params[2] - Γ * δ_compressed_params[3]
    αₛ = fid_params.αₛ + δ_compressed_params[3]

    return Aₛ, nₛ, αₛ
end

default_prior_compressed = (;
    δΔ2star = Uniform(-0.2, 1.0),
    δnstar = Uniform(-0.3, 0.3),
    δαstar = Uniform(-0.5, 0.5),
)

@model function model_lin𝐏_compressed(T², lrm::LymanRedshiftMapping, fiducial_params)
    δΔ2star ~ default_prior_compressed.δΔ2star
    δnstar ~ default_prior_compressed.δnstar
    δαstar ~ default_prior_compressed.δαstar

    Δ2star = fiducial_params.Δ2star + δΔ2star
    nstar = fiducial_params.nstar + δnstar
    αstar = fiducial_params.αstar + δαstar

    primordial_params = compressed_to_primordial([Δ2star, nstar, αstar], [δΔ2star, δnstar, δαstar], fiducial_params, lrm)
    Aₛ := primordial_params[1]
    nₛ := primordial_params[2]
    αₛ := primordial_params[3]

    ks = logrange(minimum(T².x), maximum(T².x), 1000)
    lin𝐏_mod = LogLogInterpolation(ks, lin𝐏_ΛαβCDM.(Ref(T²), ks, Aₛ, nₛ, αₛ); extrap = Extrap(:extend))

    return lin𝐏_mod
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

# PairPlots.jl formatter
function margin_confidence_default_formatter(low, mid, high)
    largest_error = max(abs(high), abs(low))
    # Fallback for series with no variance
    if largest_error == 0
        if mid == 0
            digits_after_dot = 0
        else
            digits_after_dot = max(0, 1 - round(Int, log10(abs(mid))))
        end
        title = @sprintf("%.*f", digits_after_dot, mid)
        return title
    end

    digits_after_dot = max(0, 1 - round(Int, log10(largest_error)))
    use_scientific = digits_after_dot > 4

    if use_scientific
        if round(low, digits = digits_after_dot) == round(high, digits = digits_after_dot)
            title = Makie.rich(
                "(",
                @sprintf("%.1f", mid * 10^(digits_after_dot - 1)),
                " ± ",
                @sprintf("%.1f", high * 10^(digits_after_dot - 1)),
                ") × 10",
                Makie.superscript(@sprintf("-%d", digits_after_dot - 1))
            )
        else
            title = Makie.rich(
                "( ",
                @sprintf("%.1f", mid * 10^(digits_after_dot - 1)),
                Makie.left_subsup(
                    @sprintf("-%.1f", low * 10^(digits_after_dot - 1)),
                    @sprintf("+%.1f", high * 10^(digits_after_dot - 1))
                ),
                " ) × 10",
                Makie.superscript(@sprintf("-%d", digits_after_dot - 1))
            )
        end
    else
        if round(low, digits = digits_after_dot) == round(high, digits = digits_after_dot)
            title = Makie.rich(
                @sprintf("%.*f", digits_after_dot, mid),
                " ± ",
                @sprintf("%.*f", digits_after_dot, high),
            )
        else
            title = Makie.rich(
                @sprintf("%.*f", digits_after_dot, mid),
                Makie.left_subsup(
                    @sprintf("−%.*f", digits_after_dot, low),
                    @sprintf("+%.*f", digits_after_dot, high),
                )
            )
        end
    end

    return title
end

function nozero_formatter(low, mid, high)
    err = max(abs(low), abs(high))
    if err > 0
        digits = max(0, 1 - round(Int, log10(err)))   # same as the package's rule
        round(mid, digits = digits) == 0 && (mid = 0.0) # catches -1e-17 etc.
    end
    mid == 0 && (mid = 0.0)                           # catches exact -0.0
    return margin_confidence_default_formatter(low, mid, high)
end

scenario_labels = (;
    conservative = "Conservative",
    moderate = "Moderate",
    aggressive = "Aggressive",
    planck = "Planck",
    forecast = "Forecast",
)

scenario_attrs = (;
    conservative = (; color = Makie.ColorSchemes.batlowS[1], linestyle = :solid),
    moderate = (; color = Makie.ColorSchemes.batlowS[7], linestyle = :dash),
    aggressive = (; color = Makie.ColorSchemes.batlowS[4], linestyle = :dot),
    planck = (; color = :red, linestyle = :solid),
    forecast = (; color = Makie.ColorSchemes.batlowS[3], linestyle = :dot),
)

# %% Helpers

"""
    sample_from_fisher(θs, Fs; F_prior=nothing, vars=())

Sample from a Fisher matrix using a multivariate normal distribution.
Includes optional prior and variable selection.
"""
function sample_from_fisher(θs, Fs, n_samples = 100_000; F_prior = nothing, vars = (), bounds = (;))
    if F_prior !== nothing
        Fs += F_prior
    end

    Cs = ComponentArray(inv(Fs), ComponentArrays.getaxes(Fs))[vars, vars]
    dist = MvNormal(Vector(θs[vars]), Symmetric(Cs))
    samples = rand(dist, n_samples)'
    df = DataFrame(samples, ComponentArrays.labels(θs[vars]))

    # Enforce bounds if provided
    if bounds !== nothing
        for (var, (lower, upper)) in pairs(bounds)
            df = filter(row -> row[var] >= lower && row[var] <= upper, df)
        end
    end
    return df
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
        readdlm(planck_covfile, Float64; comments = true)::Matrix{Float64},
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

    # Shift the sample
    planck_bf[:logA] = log(θ[:Aₛ1e9] * 1.0e1)
    planck_bf[:ns] = θ[:nₛ]
    planck_bf[:nrun] = θ[:αₛ]
    if run_run
        planck_bf[:nrunrun] = θ[:βₛ]
    end

    samples = if run_run
        sample_from_cov(planck_bf, planck_cov; vars = (:logA, :ns, :nrun, :nrunrun))
    else
        sample_from_cov(planck_bf, planck_cov; vars = (:logA, :ns, :nrun))
    end
    df = DataFrame(
        :Aₛ1e9 => Float64[], :nₛ => Float64[], :αₛ => Float64[], :βₛ => Float64[], :logproposal => Float64[]
    )

    dist_primordial = if run_run
        MvNormal(planck_bf[(:logA, :ns, :nrun, :nrunrun)], planck_cov[(:logA, :ns, :nrun, :nrunrun), (:logA, :ns, :nrun, :nrunrun)])
    else
        MvNormal(planck_bf[(:logA, :ns, :nrun)], planck_cov[(:logA, :ns, :nrun), (:logA, :ns, :nrun)])
    end
    for sample in eachrow(samples)
        _Aₛ1e9 = exp(sample.logA) * 1.0e-1
        _nₛ = sample.ns
        _αₛ = sample.nrun
        _βₛ = run_run ? sample.nrunrun : zero(Float64)

        logP = if run_run
            loglikelihood(dist_primordial, [sample.logA, sample.ns, sample.nrun, sample.nrunrun])
        else
            loglikelihood(dist_primordial, [sample.logA, sample.ns, sample.nrun])
        end
        push!(df, [_Aₛ1e9, _nₛ, _αₛ, _βₛ, logP])
    end

    return df
end

function compressed_parameters_for_planck(samples, lrm, transfer_square, fid_compressed, compressed_covariance = get_DESI_compressed_covariance(); runrun = true, curvature = false)
    vars = runrun ? [:Aₛ1e9, :nₛ, :αₛ, :βₛ] : [:Aₛ1e9, :nₛ, :αₛ]
    dist = curvature ? MvNormal([fid_compressed[1], fid_compressed[2], fid_compressed[3]], compressed_covariance) : MvNormal([fid_compressed[1], fid_compressed[2]], compressed_covariance)
    return runrun ? DataFrames.select(
            samples, :, vars => ByRow(
                (Aₛ1e9, nₛ, αₛ, βₛ) -> let
                    _pslin = (model_lin𝐏_ΛαβCDM(transfer_square) | (; Aₛ1e9 = Aₛ1e9, nₛ, αₛ, βₛ))()
                    _compressed_params = extract_compressed_parameters(_pslin, lrm)
                    _δ = _compressed_params .- fid_compressed
                    (curvature ? loglikelihood(dist, [_compressed_params[1], _compressed_params[2], _compressed_params[3]]) : loglikelihood(dist, [_compressed_params[1], _compressed_params[2]])), _δ[1], _δ[2]
            end
            ) => [:loglikelihood, :δΔ2star, :δnstar]
        ) : DataFrames.select(
            samples, :, vars => ByRow(
                (Aₛ1e9, nₛ, αₛ) -> let
                    _pslin = (model_lin𝐏_ΛαβCDM(transfer_square) | (; Aₛ1e9 = Aₛ1e9, nₛ, αₛ, βₛ = 0.0))()
                    _compressed_params = extract_compressed_parameters(_pslin, lrm)
                    _δ = _compressed_params .- fid_compressed
                    (curvature ? loglikelihood(dist, [_compressed_params[1], _compressed_params[2], _compressed_params[3]]) : loglikelihood(dist, [_compressed_params[1], _compressed_params[2]])), _δ[1], _δ[2]
            end
            ) => [:loglikelihood, :δΔ2star, :δnstar]
        )
end


function importance_resampling(samples; n = nrow(samples))
    maxlogw = maximum(samples[!, :loglikelihood])
    weights = exp.(samples[!, :loglikelihood] .- maxlogw)
    w = ProbabilityWeights(weights)
    # Resample
    samples_arr = [collect(values(samples[i, :])) for i in 1:nrow(samples)]
    new_samples = sample(samples_arr, w, n)
    return DataFrame(permutedims(reduce(hcat, new_samples)), names(samples))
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
    for k in keys(first(ComponentArrays.getaxes(F)))
        if k in keys(prior)
            prior[k] isa Normal || continue # Only handle Normal priors
            F[k, k] = 1 / var(prior[k])
        end
    end
    return F
end

function prior_from_scenario(scenario::Symbol, fit)
    default = default_prior()
    prior = if scenario == :conservative
        (;
            log_f_HCD_LLS = Normal(fit[:log_f_HCD_LLS], abs(support(default[:log_f_HCD_LLS]).ub - fit[:log_f_HCD_LLS])),
            log_f_HCD_subDLA = Normal(fit[:log_f_HCD_subDLA], abs(support(default[:log_f_HCD_subDLA]).ub - fit[:log_f_HCD_subDLA])),
            log_f_HCD_smallDLA = Normal(fit[:log_f_HCD_smallDLA], abs(support(default[:log_f_HCD_smallDLA]).ub - fit[:log_f_HCD_smallDLA])),
            log_f_HCD_largeDLA = Normal(fit[:log_f_HCD_largeDLA], abs(support(default[:log_f_HCD_largeDLA]).ub - fit[:log_f_HCD_largeDLA])),
        )
    elseif scenario == :moderate
        (;
            α_β = Normal(fit[:α_β], 0.25 * abs(fit[:α_β])),
            γ_β = Normal(fit[:γ_β], 0.25 * abs(fit[:γ_β])),
            α_F = Normal(fit[:α_F], 0.25 * abs(fit[:α_F])),
            γ_F = Normal(fit[:γ_F], 0.25 * abs(fit[:γ_F])),
            α_ct = Normal(fit[:α_ct], 0.25 * abs(fit[:α_ct])),
            γ_ct = Normal(fit[:γ_ct], 0.25 * abs(fit[:γ_ct])),
            log_f_HCD_LLS = Normal(fit[:log_f_HCD_LLS], abs(support(default[:log_f_HCD_LLS]).ub - fit[:log_f_HCD_LLS])),
            log_f_HCD_subDLA = Normal(fit[:log_f_HCD_subDLA], abs(support(default[:log_f_HCD_subDLA]).ub - fit[:log_f_HCD_subDLA])),
            log_f_HCD_smallDLA = Normal(fit[:log_f_HCD_smallDLA], abs(support(default[:log_f_HCD_smallDLA]).ub - fit[:log_f_HCD_smallDLA])),
            log_f_HCD_largeDLA = Normal(fit[:log_f_HCD_largeDLA], abs(support(default[:log_f_HCD_largeDLA]).ub - fit[:log_f_HCD_largeDLA])),
        )
    elseif scenario == :aggressive
        (;
            α_β = Normal(fit[:α_β], 0.25 * abs(fit[:α_β])),
            γ_β = Normal(fit[:γ_β], 0.25 * abs(fit[:γ_β])),
            α_F = Normal(fit[:α_F], 0.25 * abs(fit[:α_F])),
            γ_F = Normal(fit[:γ_F], 0.25 * abs(fit[:γ_F])),
            α_ct = Normal(fit[:α_ct], 0.25 * abs(fit[:α_ct])),
            γ_ct = Normal(fit[:γ_ct], 0.25 * abs(fit[:γ_ct])),
            log_f_HCD_LLS = Normal(fit[:log_f_HCD_LLS], 0.35),
            log_f_HCD_subDLA = Normal(fit[:log_f_HCD_subDLA], 1.3),
            log_f_HCD_smallDLA = Normal(fit[:log_f_HCD_smallDLA], 0.2),
            log_f_HCD_largeDLA = Normal(fit[:log_f_HCD_largeDLA], 0.9),
        )
    end
    return merge(default, prior)
end

"""
    save_mode_diagnostic(filename, mode_result, data; description = "Best fit summary", include_nuissance = false)

Save a diagnostic summary of the best fit mode to a file.
"""
function save_mode_diagnostic(filename, model, mode_result, data; description = "Best fit summary")
    m_bf = (model | mode_result.params)()
    r = vecflattened(flux𝐏(data, m_bf) .- data.flux𝐏)
    χ² = dot(r, data.Σ \ r)
    dof = sum(length.(data.flux𝐏)) - length(rand(model))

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


function plot_corr_and_pca(basepath, F::AbstractMatrix; threshold = 0.4, idx_split = 0, rescale_by_corr = false)
    C = ComponentMatrix(inv(F), ComponentArrays.getaxes(F))
    σ = ComponentVector(sqrt.(diag(C)), ComponentArrays.getaxes(F)[1])
    𝒞 = ComponentMatrix(C ./ (σ * σ'), ComponentArrays.getaxes(F))
    F = rescale_by_corr ? ComponentMatrix(Symmetric(diagm(σ) * Matrix(F) * diagm(σ)), ComponentArrays.getaxes(C)) : F
    λ, V = eigen(Matrix(F))

    param_names = [latex.(keys(ComponentArrays.getaxes(F)[1]))...]
    n_params = length(param_names)
    # Correlation matrix plot
    let
        f = Figure(size = (400, 400), fontsize = 9)

        ax = Makie.Axis(
            f[2, 1];
            xticks = (1:n_params, param_names),
            xticklabelrotation = 45,
            yticks = (1:n_params, reverse(param_names)),
            yticklabelsize = 7,
            xticklabelsize = 7,
        )

        # Only show the lower triangle of the correlation matrix
        mask = [i >= j for i in 1:n_params, j in 1:n_params]
        𝒞_masked = Matrix(𝒞) .* mask
        𝒞_masked[.!mask] .= NaN
        # Plot the heatmap
        hm = heatmap!(ax, reverse(𝒞_masked, dims = 1)', colormap = :vik, colorrange = (-1, 1), nan_color = :white)
        # Add the correlation values to the heatmap
        for i in 1:n_params
            for j in 1:i
                i_rev = n_params - i + 1
                if abs(𝒞_masked[i, j]) >= threshold
                    text!(
                        ax, j, i_rev,
                        text = @sprintf("%+.*f", 2, 𝒞_masked[i, j]) |> latexstring,
                        align = (:center, :center),
                        fontsize = 4,
                        color = :white,
                    )
                end
            end
        end
        Colorbar(f[1, 1], hm, label = "Correlation", vertical = false)
        if idx_split > 0
            vlines!(ax, idx_split + 0.5; color = :black, linewidth = 1)
        end
        colsize!(f.layout, 1, Aspect(2, 1.0))
        resize_to_layout!(f)
        # resize_to_layout!(f)
        save(basepath * "-corr.pdf", f)
    end

    # PCA plot
    let
        f = Figure(size = (400, 400), fontsize = 9)
        # Eigenvector heatmap
        pc_labels = ["PC$i\nλ=$(round(λ[i], sigdigits = 2))" for i in eachindex(λ)]
        ax = Makie.Axis(
            f[2, 2],
            # aspect = DataAspect(),
            xticks = (1:n_params, param_names),
            xticklabelrotation = π / 4,
            xticklabelsize = 7,
            yticklabelsvisible = false,
            yticksvisible = false,
            # leftspinevisible = false,
        )
        hm = heatmap!(ax, V, colormap = :vik, colorrange = (-1, 1))
        for i in eachindex(λ), j in eachindex(λ)
            if abs(V[j, i]) >= threshold
                text!(
                    ax, j, i,
                    text = @sprintf("%+.*f", 2, V[j, i]) |> latexstring,
                    align = (:center, :center),
                    fontsize = 4,
                    color = :white,
                )
            end
        end

        Colorbar(f[1, 2], hm, label = "Component weight", vertical = false)

        strip = Makie.Axis(f[2, 1]; width = 30, rightspinevisible = false)

        cmap = cgrad(:acton, rev = true)

        h = heatmap!(
            strip, 0:1, 0.5:1:(n_params + 0.5), reshape(λ, 1, n_params);
            colormap = cmap, colorscale = log10, lowclip = first(cmap), highclip = last(cmap)
        )
        crange = extrema(λ)
        t = (log10.(λ) .- log10(crange[1])) ./ (log10(crange[2]) - log10(crange[1]))
        textcolors = [Lab(RGB(cmap[clamp(ti, 0, 1)])).l > 60 ? :black : :white for ti in t]
        text!(
            strip, fill(0.5, n_params), 1:n_params;
            text = pc_labels, align = (:center, :center), fontsize = 5, color = textcolors,
        )
        hlines!(strip, 1.5:1:(n_params - 0.5); color = :white, linewidth = 0.5)
        hlines!(ax, 1.5:1:(n_params - 0.5); color = :white, linewidth = 0.5)
        linkyaxes!(ax, strip)
        hidedecorations!(strip)
        hideydecorations!(ax)
        Colorbar(f[2, 3], h; label = L"Fisher matrix eigenvalue $\lambda$\\ (least → most constrained)", ticks = LogTicks(range(floor.(log10.(extrema(λ)))...)))
        if idx_split > 0
            vlines!(ax, idx_split + 0.5; color = :black, linewidth = 1)
        end

        colgap!(f.layout, 1, 0)
        colsize!(f.layout, 2, Aspect(2, 1.0))
        resize_to_layout!(f)

        save(basepath * "-pca.pdf", f)
    end
    return nothing
end

# Δχ² threshold at confidence level `cl`, one parameter of interest
#   sides = 1: one-sided limit at confidence `cl`  (cl > 0.5)
#   sides = 2: two-sided interval with coverage `cl`
function χ²threshold(cl; sides = 1)
    sides in (1, 2) || throw(ArgumentError("sides must be 1 or 2"))
    return quantile(Chisq(1), sides == 1 ? 2cl - 1 : cl)
end

# %% Cosmological / linear power spectrum parameters latex conversion
LoopsInTheForest.latex(::Val{:α}) = L"\alpha"
LoopsInTheForest.latex(::Val{:β}) = L"\beta"
LoopsInTheForest.latex(::Val{:γ}) = L"\gamma"
LoopsInTheForest.latex(::Val{:δ}) = L"\delta"
LoopsInTheForest.latex(::Val{:Aₛ1e9}) = L"A_{\mathrm{s}} \cdot 10^9"
LoopsInTheForest.latex(::Val{:nₛ}) = L"n_{\mathrm{s}}"
LoopsInTheForest.latex(::Val{:αₛ}) = L"\alpha_{\mathrm{s}}"
LoopsInTheForest.latex(::Val{:βₛ}) = L"\beta_{\mathrm{s}}"
LoopsInTheForest.latex(::Val{:δΔ2star}) = L"\Delta\left(\Delta^2_{\star}\right)"
LoopsInTheForest.latex(::Val{:δnstar}) = L"\Delta n_{\star}"
LoopsInTheForest.latex(::Val{:δαstar}) = L"\Delta \alpha_{\star}"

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
β_wdm = 2 * 1.12
γ_wdm = -5 / 1.12
βs = range(β_wdm - 2, β_wdm + 2, length = 5)
γs = range(γ_wdm - 3, γ_wdm + 3, length = 5)
dm_models = unique(
    vcat(
        [(; β, γ = γ_wdm) for β in βs],    # β varies, γ fixed
        [(; β = β_wdm, γ) for γ in γs],    # γ varies, β fixed
    )
)
scenarios = (; conservative = :conservative, moderate = :moderate, aggressive = :aggressive)
# 5 year data vs 1 year data
forecast_factor = 1 / 5

# Cut in velocity space
q_min = 1.0e-3
q_max = 2.8e-2

if !@isdefined(_LINEAR_PS_CACHE)
    const _LINEAR_PS_CACHE = Ref{Union{Nothing, NamedTuple}}(nothing)
end

function linear_power_spectrum!()
    cached = _LINEAR_PS_CACHE[]
    if cached === nothing
        @info "Calculating linear power spectrum..."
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

        Hs = CLASS.H_CLASS(zs, cl = cl)
        growths = CLASS.growth_CLASS(zs, cl = cl)
        kslin = collect(logrange(1.0e-3, 1.0e4; length = 1000))
        pslin = CLASS.ps_CLASS(kslin; cl = cl)
        cached = (; pslin, kslin, lrm = LymanRedshiftMapping(zs, Hs, growths, h), cl)
        _LINEAR_PS_CACHE[] = cached
    else
        @info "Skipping linear power spectrum calculation, since it's already defined..."
    end
    return cached::NamedTuple
end

(; pslin, kslin, lrm, cl) = linear_power_spectrum!()
