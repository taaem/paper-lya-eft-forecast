module CLASS
using DataInterpolations
using Statistics
using Unitful
import PhysicalConstants.CODATA2022: c_0
using PythonCall
using HDF5

using ..CosmoCore: LogSpline

const _classy_ref = Ref{Any}(nothing)

const K_S_PIVOT = 0.05 / 0.6781

function get_classy()
    if isnothing(_classy_ref[])
        _classy_ref[] = try
            pyimport("classy")
        catch e
            error("Failed to import CLASS Python module 'classy': $e")
        end
    end
    return _classy_ref[]
end

function get_default_CLASS_settings(k_max::T, zs::Vector{T}) where {T <: AbstractFloat}
    settings = Dict{String, Union{Float64, String}}(
        "P_k_max_h/Mpc" => k_max,
        "z_pk" => join(map(z -> string(z), zs), " "),
        "z_max_pk" => maximum(zs),
        "output" => "mPk", # need one to evolve perturbations
        "ic" => "ad",
        "modes" => "s",
        "gauge" => "Newtonian",
    )
    return settings
end

"""Get the linear powerspectrum as 1D spline from CLASS.

Note that the wavenumbers should have units h/Mpc and the powerspectrum is returned in units (Mpc/h)^3.

Arguments
- `ks::Vector{T}`: wavenumber grid where the power spectrum is evaluated

Optional Arguments
- `z::T=0.0`: redshift where the power spectrum is evaluated
- `set_default::Bool=true`: whether to use default CLASS settings

Returns
- `ps::Function`: interpolated linear power spectrum function
"""
function ps_CLASS(ks::Vector{T}; z::T = 0.0, cl, kwargs...) where {T <: AbstractFloat}
    try
        cl.compute()
    catch e
        error("CLASS computation failed: $e")
    end

    # Convert into h / Mpc units
    h = pyconvert(Float64, cl.h)

    # Calculate power spectrum at requested ks
    ps_grid = try
        pyconvert(Vector{Float64}, cl.get_pk_all(pylist(ks * h), z)) .* h^3
    catch e
        error("Failed to retrieve power spectrum from CLASS: $e")
    end

    # Spline the result in log-log-space for evenly spaced grid
    psitp = LogSpline(
        ps_grid, ks; extrapolation = ExtrapolationType.Extension
    )

    # Return the interpolated linear power spectrum
    return psitp
end

function load_or_generate_ps(path; cl, filename = "pslin.h5", kslin = collect(logrange(1.0e-3, 1.0e4; length = 1000)))
    filepath = joinpath(path, filename)
    return if !isfile(filepath)
        @info "Generating new linear power spectrum"
        ps = ps_CLASS(kslin; cl = cl)
        # Save as file
        HDF5.h5open(filepath, "w") do f
            write(f, ps)
        end
        @info "Saved to $filepath"
        ps
    else
        # Read as LogSpline from file
        @info "Loading linear power spectrum from $filepath"
        HDF5.h5open(filepath, "r") do f
            read(f, LogSpline)
        end
    end
end

"""Get a list of Hubble constants at given redshifts from CLASS.

Has to be called after setting up the CLASS instance.

Arguments
- `zs::Vector{T}`: redshifts where the Hubble constant is evaluated

Optional Arguments:
- `reduced_units::Bool`: whether to return H(z) in units of 100 km/s/Mpc
"""
function H_CLASS(zs::Vector{T}; cl, reduced_units::Bool = false) where {T <: AbstractFloat}
    try
        cl.compute()
    catch e
        error("CLASS computation failed: $e")
    end

    # Retrieve Hubble constants at requested redshifts
    return try
        H = pyconvert(Vector{Float64}, cl.Hubble(pylist(zs)))
        if !reduced_units
            H *= ustrip(u"km/s", float(c_0))
        end
        H
    catch e
        error("Failed to retrieve Hubble constants from CLASS: $e")
    end
end

"""Get a list of growth factors at given redshifts from CLASS.

Has to be called after setting up the CLASS instance.

Arguments
- `zs::Vector{T}`: redshifts where the Hubble constant is evaluated
"""
function growth_CLASS(zs::Vector{T}; cl) where {T <: AbstractFloat}
    try
        cl.compute()
    catch e
        error("CLASS computation failed: $e")
    end

    # Retrieve Hubble constants at requested redshifts
    return try
        pyconvert(Vector{Float64}, cl.scale_independent_growth_factor.(zs))
    catch e
        error("Failed to retrieve the growth factor from CLASS: $e")
    end
end
"""
    get_velocity_conversion(zs)

Get the velocity conversion per redshift as a vector.
"""
function get_velocity_conversion(zs; cl, unit_h = true)
    H0 = H_CLASS([0.0]; cl = cl)[1]
    h = H0 / 100.0
    hubble_at_zs = H_CLASS(zs; cl = cl)
    return if unit_h
        # vector of conversion factors for each redshift, in units of km/s per (h/Mpc)
        hubble_at_zs ./ (1 .+ zs) / h  # in km/s
    else
        # vector of conversion factors for each redshift, in units of km/s per (1/Mpc)
        hubble_at_zs ./ (1 .+ zs)  # in km/s
    end
end

function get_matter_transfer_square(ks, Aₛ, nₛ, αₛ = 0.0; cl, k_pivot = K_S_PIVOT)
    ps_grid = ps_CLASS(ks; cl = cl)

    # Calculate analytic expression
    ps_analytic = Aₛ .* (ks ./ k_pivot) .^ (nₛ .- 1 .+ 0.5 .* αₛ * log.(ks ./ k_pivot)) .* 2 .* π .^ 2 ./ ks .^ 3

    # get transfer function square
    transfer_square = exp.(ps_grid._itp.u) ./ ps_analytic

    return LogSpline(transfer_square, ks; extrapolation = ExtrapolationType.Extension)
end

end
