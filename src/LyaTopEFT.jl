module LyαTopEFT
@doc raw"""
    LyαTopEFT

Module for computing the Lyman-alpha forest power spectrum using a top-down EFT approach. This version has been adapted for the DESI analysis and does not fully match the original code anymore.
The EFT model:

```math
P_{F,1D}(k_{\parallel}, z)=A(z)\,C_{\mathrm{metals}}(k_{\parallel}, z)\,C_{\mathrm{HCD}}(k_{\parallel}, z)\exp\!\left[-\left(\frac{k_{\parallel}}{k_s(z)}\right)^2\right]\left(I_0+I_{ct}+2\beta I_2+\beta^2 I_4\right) + C_{\mathrm{SiII-SiII}}(k_{\parallel}, z)
```
"""


using ..CosmoCore
using DataInterpolations
using Turing
# using DynamicPPL
using OptimizationOptimJL
using HCubature
using Integrals: HCubatureJL
using ForwardDiff
using CurveFit
using LaTeXStrings
using ArraysOfArrays
using PDMats

# Pivot scale of redshift evolution for bias parameters
const Z_PIVOT = 3.0

const K_S_PIVOT = 0.05 / 0.6781

"""
    BiasParameters{T}

Struct to hold bias parameters for the Lyα forest model.

# Fields
- `α_β::T`: Amplitude of velocity gradient bias (default: 1.0)
- `γ_β::T`: Redshift evolution exponent for velocity gradient bias (default: 0.0)
- `α_F::T`: Amplitude of flux bias (default: 1.0)
- `γ_F::T`: Redshift evolution exponent for flux bias (default: 0.0)
- `α_ct::T`: Amplitude of counterterm (default: 0.0)
- `γ_ct::T`: Redshift evolution exponent for counterterm (default: 0.0)
"""
Base.@kwdef struct BiasParameters{T}
    # Velocity gradient bias parameters
    α_β::T = T(1.0)
    γ_β::T = T(0.0)

    # Flux amplitude bias parameters
    α_F::T = T(1.0)
    γ_F::T = T(0.0)

    # Counter term
    α_ct::T = T(0.0)
    γ_ct::T = T(0.0)
end

function BiasParameters(; α_β, γ_β, α_F, γ_F, α_ct, γ_ct)
    T = promote_type(
        typeof(α_β), typeof(γ_β), typeof(α_F),
        typeof(γ_F), typeof(α_ct), typeof(γ_ct)
    )
    return BiasParameters{T}(; α_β, γ_β, α_F, γ_F, α_ct, γ_ct)
end

@inline function BiasParameters{T}(u::AbstractVector{T}) where {T}
    @inbounds return BiasParameters{T}(u[1], u[2], u[3], u[4], u[5], u[6])
end

function Base.show(io::IO, params::BiasParameters{T}) where {T}
    println(io, "BiasParameters{", T, "}:")
    println(io, "  α_β: ", params.α_β)
    println(io, "  γ_β: ", params.γ_β)
    println(io, "  α_F: ", params.α_F)
    println(io, "  γ_F: ", params.γ_F)
    println(io, "  α_ct: ", params.α_ct)
    return print(io, "  γ_ct: ", params.γ_ct)
end

"""
    NuissanceParameters{T}

Struct to hold nuissance parameters for the Lyα forest model.

# Fields
## Metals
- `f_SiIII::T`: Amplitude of the Lyα–SiIII correlated metal contamination (default: 6.0e-3)
- `f_SiII::T`: Amplitude of the Lyα–SiII metal contamination (default: 0.0)
- `f_SiII_SiII::T`: Amplitude of the SiII–SiII additive contamination term (default: 0.0)
- `r_SiIIa::T`: Line-strength ratio modifier for the SiIIa/SiIIb transition (default: 0.0)
- `r_SiII_SiIII::T`: Cross-correlation amplitude modifier between SiII and SiIII (default: 0.0)
- `k_SiIII::T`: Scale controlling decorrelation for SiIII features (default: 0.0)
- `k_SiII::T`: Scale controlling decorrelation for SiII features (default: 0.0)
- `k_SiII_SiII::T`: Damping/width scale for the SiII–SiII additive term (default: 0.0)

## HCD (high-column-density absorber) parameters:
- `f_HCD_LLS::T`: Fractional amplitude for the Lyman-limit systems (LLS) contribution (default: 0.0)
- `f_HCD_subDLA::T`: Fractional amplitude for sub-DLA systems (default: 0.0)
- `f_HCD_smallDLA::T`: Fractional amplitude for small DLA systems (default: 0.0)
- `f_HCD_largeDLA::T`: Fractional amplitude for large DLA systems (default: 0.0)
"""
Base.@kwdef struct NuissanceParameters{T}
    # Metals
    f_SiIII::T = T(6.0e-3)
    f_SiII::T = T(0.0)
    f_SiII_SiII::T = T(0.0)
    r_SiIIa::T = T(0.0)
    r_SiII_SiIII::T = T(0.0)
    k_SiIII::T = T(0.0)
    k_SiII::T = T(0.0)
    k_SiII_SiII::T = T(0.0)

    # HCD
    f_HCD_LLS::T = T(0.0)
    f_HCD_subDLA::T = T(0.0)
    f_HCD_smallDLA::T = T(0.0)
    f_HCD_largeDLA::T = T(0.0)
end

function NuissanceParameters(; f_SiIII, f_SiII, f_SiII_SiII, r_SiIIa, r_SiII_SiIII, k_SiIII, k_SiII, k_SiII_SiII, f_HCD_LLS, f_HCD_subDLA, f_HCD_smallDLA, f_HCD_largeDLA)
    T = promote_type(
        typeof(f_SiIII), typeof(f_SiII), typeof(f_SiII_SiII),
        typeof(r_SiIIa), typeof(r_SiII_SiIII), typeof(k_SiIII),
        typeof(k_SiII), typeof(k_SiII_SiII),
        typeof(f_HCD_LLS), typeof(f_HCD_subDLA), typeof(f_HCD_smallDLA), typeof(f_HCD_largeDLA)
    )
    return NuissanceParameters{T}(; f_SiIII, f_SiII, f_SiII_SiII, r_SiIIa, r_SiII_SiIII, k_SiIII, k_SiII, k_SiII_SiII, f_HCD_LLS, f_HCD_subDLA, f_HCD_smallDLA, f_HCD_largeDLA)
end

@inline function NuissanceParameters{T}(u::AbstractVector{T}) where {T}
    @inbounds return NuissanceParameters{T}(u[1], u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12])
end

function Base.show(io::IO, params::NuissanceParameters{T}) where {T}
    println(io, "NuissanceParameters{", T, "}:")
    println(io, "  f_SiIII: ", params.f_SiIII)
    println(io, "  f_SiII: ", params.f_SiII)
    println(io, "  f_SiII_SiII: ", params.f_SiII_SiII)
    println(io, "  r_SiIIa: ", params.r_SiIIa)
    println(io, "  r_SiII_SiIII: ", params.r_SiII_SiIII)
    println(io, "  k_SiIII: ", params.k_SiIII)
    println(io, "  k_SiII: ", params.k_SiII)
    println(io, "  k_SiII_SiII: ", params.k_SiII_SiII)
    println(io, "  f_HCD_LLS: ", params.f_HCD_LLS)
    println(io, "  f_HCD_subDLA: ", params.f_HCD_subDLA)
    println(io, "  f_HCD_smallDLA: ", params.f_HCD_smallDLA)
    return print(io, "  f_HCD_largeDLA: ", params.f_HCD_largeDLA)
end

function getprettylabel(param::Symbol)
    if param == :α_β
        return L"\alpha_\beta"
    elseif param == :γ_β
        return L"\gamma_\beta"
    elseif param == :α_F
        return L"\alpha_F"
    elseif param == :γ_F
        return L"\gamma_F"
    elseif param == :α_ct
        return L"\alpha_{\text{ct}}"
    elseif param == :γ_ct
        return L"\gamma_{\text{ct}}"
    elseif param == :f_SiIII
        return L"f_{\text{SiIII}}"
    elseif param == :log_f_SiIII
        return L"\ln f_{\text{SiIII}}"
    elseif param == :f_SiII
        return L"f_{\text{SiII}}"
    elseif param == :log_f_SiII
        return L"\ln f_{\text{SiII}}"
    elseif param == :f_SiII_SiII
        return L"f_{\text{SiII‐SiII}}"
    elseif param == :log_f_SiII_SiII
        return L"\ln f_{\text{SiII‐SiII}}"
    elseif param == :r_SiIIa
        return L"r_{\text{SiIIa}}"
    elseif param == :log_r_SiIIa
        return L"\ln r_{\text{SiIIa}}"
    elseif param == :r_SiII_SiIII
        return L"r_{\text{SiII‐SiIII}}"
    elseif param == :log_r_SiII_SiIII
        return L"\ln r_{\text{SiII‐SiIII}}"
    elseif param == :k_SiIII
        return L"k_{\text{SiIII}}"
    elseif param == :log_k_SiIII
        return L"\ln k_{\text{SiIII}}"
    elseif param == :k_SiII
        return L"k_{\text{SiII}}"
    elseif param == :log_k_SiII
        return L"\ln k_{\text{SiII}}"
    elseif param == :k_SiII_SiII
        return L"k_{\text{SiII‐SiII}}"
    elseif param == :log_k_SiII_SiII
        return L"\ln k_{\text{SiII‐SiII}}"
    elseif param == :R_SiII_SiIII
        return L"R_{\text{SiII‐SiIII}}"
    elseif param == :c_SiII_SiII
        return L"c_{\text{SiII‐SiIII}}"
    elseif param == :f_HCD_LLS
        return L"f^{\text{HCD}}_{\text{LLS}}"
    elseif param == :log_f_HCD_LLS
        return L"\ln f^{\text{HCD}}_{\text{LLS}}"
    elseif param == :f_HCD_subDLA
        return L"f^{\text{HCD}}_{\text{subDLA}}"
    elseif param == :log_f_HCD_subDLA
        return L"\ln f^{\text{HCD}}_{\text{subDLA}}"
    elseif param == :f_HCD_smallDLA
        return L"f^{\text{HCD}}_{\text{smallDLA}}"
    elseif param == :log_f_HCD_smallDLA
        return L"\ln f^{\text{HCD}}_{\text{smallDLA}}"
    elseif param == :f_HCD_largeDLA
        return L"f^{\text{HCD}}_{\text{largeDLA}}"
    elseif param == :log_f_HCD_largeDLA
        return L"\ln f^{\text{HCD}}_{\text{largeDLA}}"
    elseif param == :Aₛ1e9
        return L"A_{\mathrm{s}} \cdot 10^9"
    elseif param == :nₛ
        return L"n_{\mathrm{s}}"
    elseif param == :αₛ
        return L"\alpha_{\mathrm{s}}"
    elseif param == :βₛ
        return L"\beta_{\mathrm{s}}"
    elseif param == :δΔ2star
        return L"\Delta\left(\Delta^2_{\star}\right)"
    elseif param == :δnstar
        return L"\Delta n_{\star}"
    elseif param == :δαstar
        return L"\Delta \alpha_{\star}"
    end
end

# Velocity gradient bias β = f b_η / b_1
# expanded as β = α_β (a(z_pivot)/a(z))^γ_β
function bias_β(z::T, bias_params::BiasParameters) where {T}
    return bias_params.α_β * (one(T) + z)^(bias_params.γ_β) /
        (one(T) + Z_PIVOT)^(bias_params.γ_β)
end

# Amplitude bias A(z) = α_F (a(z_pivot)/a(z))^γ_F
function bias_A(z::T, bias_params::BiasParameters) where {T}
    return bias_params.α_F * (one(T) + z)^(bias_params.γ_F) /
        (one(T) + Z_PIVOT)^(bias_params.γ_F)
end

# Counterterm coefficient c_ct(z) = α_ct (a(z_pivot)/a(z))^γ_ct
function counterterm_ct(z::T, bias_params::BiasParameters) where {T}
    return bias_params.α_ct * (one(T) + z)^(bias_params.γ_ct) /
        (one(T) + Z_PIVOT)^(bias_params.γ_ct)
end

function thermal_broadening(k_parallel::T, z::T; k_s::T = T(0.11)) where {T}
    return exp(-(k_parallel / k_s)^2)
end

function get_F_bar(z)
    return exp(-0.0025 * (1 + z)^3.7)
end

# Calculate the metal correction from the nuissance parameters comments are referring to Chaves-Montero, J. et al. (2026) “Cosmological analysis of the DESI DR1 Lyman alpha 1D power spectrum.” arXiv. Available at: https://doi.org/10.48550/arXiv.2601.21432.
function metal_correction(
        k_parallel::T,
        z;
        params::NuissanceParameters = NuissanceParameters{T}(),
        # Velocity separations from Table 2 [km / s]
        ΔV_LyaSiIII = 2264.99,
        ΔV_LyaSiIIb = 5573.01,
        ΔV_LyaSiIIa = 6292.4,
        ΔV_SiIIb_SiIII = 3308.02,
        ΔV_SiIIa_SiIII = 4027.41,
        ΔV_SiII_SiII = 719.39,
        # Oscillator strength ratio r = (f_SiIIa * λ_SiIIa) / (f_SiIIb * λ_SiIIb)
        r_ab = (0.277 * 1190.42) / (0.575 * 1193.28),
        r_ac = (0.277 * 1190.42) / (1.22 * 1260.42),
        r_bc = (0.575 * 1193.28) / (1.22 * 1260.42),
        r_a3 = (0.277 * 1190.42) / (1.67 * 1206.51),
        r_b3 = (0.575 * 1193.28) / (1.67 * 1206.51),
        # mean flux
        F_bar = F_bar(z),
    ) where {T}

    # Amplitude scalings A_x = f_x / (1 - F_bar)  (eq. 4.1)
    A_SiIII = params.f_SiIII / (1 - F_bar)
    A_SiII = r_b3 * params.f_SiII / (1 - F_bar) # Note the factor of r_b3 as in github.com/igmhub/cup1d/blob/main/cup1d/contaminants/si_add.py#L186

    # Scale-dependent decorrelation factors D_x = 2 - 2/(1 + exp(-k / k_x))
    D_SiIII = 2 - 2 / (1 + exp(-k_parallel / params.k_SiIII))
    D_SiII = 2 - 2 / (1 + exp(-k_parallel / params.k_SiII))

    # C_Lyα-SiIII  (eq. 4.3, with decorrelation on cross term)
    C_LyaSiIII = A_SiIII^2 + D_SiIII * 2 * A_SiIII * cos(k_parallel * ΔV_LyaSiIII)

    r = r_ab * params.r_SiIIa  # effective Siiia/Siiib ratio (eq. 4, deviations from optically thin)

    # C_Lyα-SiII  (eq. 4.4, with decorrelation on cross terms)
    C_LyaSiII = A_SiII^2 * (1 + r^2) +
        D_SiII * 2 * A_SiII * (
        cos(k_parallel * ΔV_LyaSiIIb) +
            r * cos(k_parallel * ΔV_LyaSiIIa)
    )

    # C_SiII-SiIII  (eq. 4.5, with rSiII_SiIII deviation from optically thin)
    C_SiII_SiIII = 2 * A_SiIII * A_SiII * params.r_SiII_SiIII * (
        cos(k_parallel * ΔV_SiIIb_SiIII) +
            r * cos(k_parallel * ΔV_SiIIa_SiIII)
    )

    multiplicative = 1 + C_LyaSiIII + C_LyaSiII + C_SiII_SiIII

    # C_SiIIa-SiIIb  (eq. 4.6, additive) Note that this was taken from: github.com/igmhub/cup1d/blob/main/cup1d/contaminants/si_add.py#L186
    C_SiII_SiII = params.f_SiII_SiII^2 * r_bc^2 * (
        1 + r_ab^2 +
            2 * r_ab * cos(k_parallel * ΔV_SiII_SiII)
    ) * exp(-k_parallel^2 / params.k_SiII_SiII^2)

    additive = C_SiII_SiII

    return multiplicative, additive
end

# Calculate the HCD correction as in Chaves-Montero, J. et al. (2026) “Cosmological analysis of the DESI DR1 Lyman alpha 1D power spectrum.” arXiv. Available at: https://doi.org/10.48550/arXiv.2601.21432.
const HCD_PARAMS = (;
    f_HCD_LLS = (a₀ = 2.2001, a₁ = 0.0134, b₀ = 36.449, b₁ = -0.0674),
    f_HCD_subDLA = (a₀ = 1.5083, a₁ = 0.0994, b₀ = 81.388, b₁ = -0.2287),
    f_HCD_smallDLA = (a₀ = 1.1415, a₁ = 0.0937, b₀ = 162.95, b₁ = 0.0126),
    f_HCD_largeDLA = (a₀ = 0.8633, a₁ = 0.2943, b₀ = 429.58, b₁ = -0.4964),
)

const HCD_FIELDS = propertynames(HCD_PARAMS)

@inline function compute_hcd_params(z, params)
    return map(HCD_FIELDS) do sym
        p = getfield(HCD_PARAMS, sym)
        a = p.a₀ * ((1 + z) / 3)^p.a₁
        b = p.b₀ * ((1 + z) / 3)^p.b₁
        f = getfield(params, sym)
        return (f, a, b)
    end
end

function hcd_correction(
        k_parallel::T,
        hcd_params
    ) where {T}

    C_HCD = one(T)

    for (f, a, b) in hcd_params
        C_HCD += f * (a * exp(b * k_parallel) - one(T))^(-2)
    end

    return C_HCD
end

"""
    ps1d_eft!(out, ks, zs, integrals; bias_params)

Compute the Lyα forest 1D power spectrum model for given wave numbers, redshifts, and 1D power spectrum components.

# Arguments
- `out::AbstractVector{<:AbstractVector}`: Pre-allocated output array to store the model predictions (size: length(zs) x length(ks))
- `ks::AbstractVector{<:AbstractVector{T}}`: 2D array of wave numbers (size: length(zs) x length(ks))
- `zs::AbstractVector`: Vector of redshifts (size: length(zs))
- `integrals::AbstractVector`: Pre-computed 1D power spectrum components from the model
- `bias_params::BiasParameters`: Bias parameters for the model (optional, default: BiasParameters with default values)
- `nuissance_params::NuissanceParameters`: Nuissance parameters for the model (optional, default: NuissanceParameters with default values)
"""
function ps1d_eft!(
        out::AbstractVector{<:AbstractVector},
        ks::AbstractVector{<:AbstractVector{T}},
        zs::AbstractVector,
        integrals::AbstractVector;
        bias_params::BiasParameters = BiasParameters{T}(),
        nuissance_params::NuissanceParameters = NuissanceParameters{T}(),
        F_bar = get_F_bar.(zs),
    ) where {T}
    @inbounds for (i_z, z) in enumerate(zs)

        # Compute bias and counterterm grids for this redshift slice
        β = bias_β(z, bias_params)
        A = bias_A(z, bias_params)
        ct = counterterm_ct(z, bias_params)
        hcd_params = compute_hcd_params(z, nuissance_params)

        _ks = ks[i_z]
        _out = out[i_z]

        for (i_k, k) in enumerate(_ks)

            # Compute the k-dependent factors for the model
            mc_factor, mc_add = metal_correction(k, z; params = nuissance_params, F_bar = F_bar[i_z])
            hcd_factor = hcd_correction(k, hcd_params)
            thermal_factor = thermal_broadening(k, z)

            # Combine all factors to compute the EFT power spectrum
            _out[i_k] =
                A *
                mc_factor *
                hcd_factor *
                thermal_factor *
                (
                integrals[i_z].u[1](k) +
                    ct +
                    2 * β * integrals[i_z].u[2](k) +
                    β^2 * integrals[i_z].u[3](k)
            ) +
                mc_add
        end
    end

    return out
end

function ps1d_eft(
        T, ks, zs, integrals; kwargs...
    )
    out = similar.(ks, T)
    return ps1d_eft!(out, ks, zs, integrals; kwargs...)
end

function default_prior_bias()
    return (;
        α_β = Uniform(-10.0, 10.0),
        γ_β = Uniform(-10.0, 10.0),
        α_F = Uniform(1.0e-3, 1.0e3),
        γ_F = Uniform(-10.0, 10.0),
        α_ct = Uniform(-500.0, 500.0),
        γ_ct = Uniform(-100.0, 100.0),
    )
end

# Priors for the EFT model
@model function get_prior_bias(prior = default_prior_bias())
    α_β ~ prior.α_β
    γ_β ~ prior.γ_β
    α_F ~ prior.α_F
    γ_F ~ prior.γ_F
    α_ct ~ prior.α_ct
    γ_ct ~ prior.γ_ct
    return BiasParameters(; α_β, γ_β, α_F, γ_F, α_ct, γ_ct)
end

# Priors are specified on the natural logarithm of all metal/HCD contaminant
# parameters (amplitudes f_*, damping scales k_*, and optically-thin-deviation
# ratios r_*), matching the DESI DR1 analysis of Chaves-Montero et al. (2026),
# arXiv:2601.21432 (tab:parameters). The sampled parameters are log_*, with the
# physical parameters recovered via * := exp(log_*) below. Note the damping
# scales k_* are in s/km here, while the paper quotes log-ranges for k in km/s;
# the conversions are indicated at each prior.
function default_prior_nuissance()
    return (;
        # log f_LyaSiIII, log f_LyaSiII in [-11, -2]
        log_f_SiIII = Uniform(-11.0, -2.0),
        log_f_SiII = Uniform(-11.0, -2.0),
        # log f_SiII_SiII in [-3, 3]
        log_f_SiII_SiII = Uniform(-3.0, 3.0),
        # Damping scales: paper gives log(k [km/s]); k [s/km] = exp(-log k [km/s]).
        # log k_LyaSiIII, log k_LyaSiII in [2, 7] (km/s) -> k in [e^-7, e^-2] s/km
        log_k_SiIII = Uniform(log(exp(-7.0)), log(exp(-2.0))),
        log_k_SiII = Uniform(log(exp(-7.0)), log(exp(-2.0))),
        # log k_SiII_SiII in [0, 7] (km/s) -> k in [e^-7, e^0] s/km
        log_k_SiII_SiII = Uniform(log(exp(-7.0)), log(exp(0.0))),
        # log r_SiIIa, log r_SiII_SiIII in [-1, 3]
        log_r_SiIIa = Uniform(-1.0, 3.0),
        log_r_SiII_SiIII = Uniform(-1.0, 3.0),
        # Ratio-model amplitudes (dimensionless, positive)
        R_SiII_SiIII = Uniform(1.0e-4, 1.0e2),
        c_SiII_SiII = Uniform(1.0e-4, 1.0e2),
        # log f_HCD_* in [-11, -0.03] (arXiv:2601.21432, tab:parameters)
        log_f_HCD_LLS = Uniform(-11.0, -0.03),
        log_f_HCD_subDLA = Uniform(-11.0, -0.03),
        log_f_HCD_smallDLA = Uniform(-11.0, -0.03),
        log_f_HCD_largeDLA = Uniform(-11.0, -0.03),
    )
end

# Priors for the SiIII metal contamination
@model function get_prior_LyaSiIII(prior = default_prior_nuissance())
    log_f_SiIII ~ prior.log_f_SiIII
    log_k_SiIII ~ prior.log_k_SiIII
    f_SiIII := exp(log_f_SiIII)
    k_SiIII := exp(log_k_SiIII)
    return (; f_SiIII, k_SiIII)
end

# Priors for the SiII metal contamination
@model function get_prior_LyaSiII(prior = default_prior_nuissance())
    log_f_SiII ~ prior.log_f_SiII
    log_k_SiII ~ prior.log_k_SiII
    log_r_SiIIa ~ prior.log_r_SiIIa
    log_r_SiII_SiIII ~ prior.log_r_SiII_SiIII
    f_SiII := exp(log_f_SiII)
    k_SiII := exp(log_k_SiII)
    r_SiIIa := exp(log_r_SiIIa)
    r_SiII_SiIII := exp(log_r_SiII_SiIII)
    return (; f_SiII, k_SiII, r_SiIIa, r_SiII_SiIII)
end

# Priors for the SiII-SiII metal contamination
@model function get_prior_SiII_SiII(prior = default_prior_nuissance())
    log_f_SiII_SiII ~ prior.log_f_SiII_SiII
    log_k_SiII_SiII ~ prior.log_k_SiII_SiII
    f_SiII_SiII := exp(log_f_SiII_SiII)
    k_SiII_SiII := exp(log_k_SiII_SiII)
    return (; f_SiII_SiII, k_SiII_SiII)
end

# New metal model priors
@model function get_prior_metals_ratio(prior = default_prior_nuissance())
    # SiIII-Lyα
    log_f_SiIII ~ prior.log_f_SiIII
    log_k_SiIII ~ prior.log_k_SiIII
    f_SiIII := exp(log_f_SiIII)
    k_SiIII := exp(log_k_SiIII)
    # SiII-Lyα
    R_SiII_SiIII ~ prior.R_SiII_SiIII
    f_SiII := R_SiII_SiIII * f_SiIII
    log_k_SiII ~ prior.log_k_SiII
    log_r_SiIIa ~ prior.log_r_SiIIa
    log_r_SiII_SiIII ~ prior.log_r_SiII_SiIII
    k_SiII := exp(log_k_SiII)
    r_SiIIa := exp(log_r_SiIIa)
    r_SiII_SiIII := exp(log_r_SiII_SiIII)
    # SiII-SiII
    c_SiII_SiII ~ prior.c_SiII_SiII
    f_SiII_SiII := c_SiII_SiII * f_SiII * 100
    log_k_SiII_SiII ~ prior.log_k_SiII_SiII
    k_SiII_SiII := exp(log_k_SiII_SiII)
    return ((; f_SiIII, k_SiIII), (; f_SiII, k_SiII, r_SiIIa, r_SiII_SiIII), (; f_SiII_SiII, k_SiII_SiII))
end

# Priors for the HCD contamination
@model function get_prior_hcd(prior = default_prior_nuissance())
    log_f_HCD_LLS ~ prior.log_f_HCD_LLS
    log_f_HCD_subDLA ~ prior.log_f_HCD_subDLA
    log_f_HCD_smallDLA ~ prior.log_f_HCD_smallDLA
    log_f_HCD_largeDLA ~ prior.log_f_HCD_largeDLA
    f_HCD_LLS := exp(log_f_HCD_LLS)
    f_HCD_subDLA := exp(log_f_HCD_subDLA)
    f_HCD_smallDLA := exp(log_f_HCD_smallDLA)
    f_HCD_largeDLA := exp(log_f_HCD_largeDLA)
    return (; f_HCD_LLS, f_HCD_subDLA, f_HCD_smallDLA, f_HCD_largeDLA)
end

# Neutral defaults — physically "off" but type-stable
const METAL_LYASIIII_OFF = (;
    f_SiIII = 0.0, k_SiIII = 1.0,
)
const METAL_LYASIII_OFF = (;
    f_SiII = 0.0, k_SiII = 1.0, r_SiIIa = 1.0, r_SiII_SiIII = 1.0,
)
const METAL_SIIII_SIII_OFF = (;
    f_SiII_SiII = 0.0, k_SiII_SiII = 1.0,
)
const HCD_OFF = (;
    f_HCD_LLS = 0.0, f_HCD_subDLA = 0.0,
    f_HCD_smallDLA = 0.0, f_HCD_largeDLA = 0.0,
)

# Nuissance priors including off switches for different contribution to make the fitting easier
@model function prior_nuissance(
        prior = default_prior_nuissance();
        fit_LyaSiIII = true,
        fit_LyaSiII = true,
        fit_SiII_SiII = true,
        fit_hcd = true,
        new_metal_model = false,
    )
    # LyaSiIII, LyaSiII, SiII_SiII = nothing, nothing, nothing

    # if new_metal_model
    #     metals ~ to_submodel(get_prior_metals_ratio(prior), false)
    #     LyaSiIII, LyaSiII, SiII_SiII = metals
    # else
    if fit_LyaSiIII
        LyaSiIII ~ to_submodel(get_prior_LyaSiIII(prior), false)
    else
        LyaSiIII = METAL_LYASIIII_OFF
    end

    if fit_LyaSiII
        LyaSiII ~ to_submodel(get_prior_LyaSiII(prior), false)
    else
        LyaSiII = METAL_LYASIII_OFF
    end

    if fit_SiII_SiII
        SiII_SiII ~ to_submodel(get_prior_SiII_SiII(prior), false)
    else
        SiII_SiII = METAL_SIIII_SIII_OFF
    end
    # end

    if fit_hcd
        hcd ~ to_submodel(get_prior_hcd(prior), false)
    else
        hcd = HCD_OFF
    end

    return NuissanceParameters(; LyaSiIII..., LyaSiII..., SiII_SiII..., hcd...)
end


default_prior() = (;
    bias = default_prior_bias(),
    nuissance = default_prior_nuissance(),
)


"""    model_1d(zs, ps1d, qs1d, P, σ)

Turing model for the Lyα forest 1D power spectrum using the EFT approach in ΛCDM.
"""
@model function model_1d(
        ps1d, data;
        F_bar = get_F_bar.(data.zs),
        fit_LyaSiIII = true, fit_LyaSiII = true,
        fit_SiII_SiII = true, fit_hcd = true, new_metal_model = false,
        prior = default_prior(),
    )
    nuissance ~ to_submodel(
        prior_nuissance(
            prior.nuissance;
            fit_LyaSiIII, fit_LyaSiII, fit_SiII_SiII, fit_hcd, new_metal_model
        ), true
    )
    bias ~ to_submodel(get_prior_bias(prior.bias), true)

    res = ps1d_eft(
        promote_type(typeof(bias.α_β), typeof(nuissance.f_SiIII)),
        data.qs, data.zs, ps1d;
        bias_params = bias,
        nuissance_params = nuissance,
        F_bar = F_bar,
    )

    data.P_vec ~ MvNormalFast(vecflattened(res), data.Σ)
    return nothing
end

# Helper for the 1D projection
function project(ps3dvel, qs1d, velocity_conversion, zs; k1dmax = 20, kfilter = 18, reltol = 1.0e-4, initdiv = 12)
    return [
        let
                prob = OneDimProjBatchProblem(
                    qs1d[:, i],
                    ps3dvel[:, i];
                    filterscale = kfilter / velocity_conversion[i],
                    qmax = k1dmax / velocity_conversion[i],
                )
                solve(prob; reltol)
        end for (i, z) in enumerate(zs)
    ]
end

# Helper for the oneloop and projection calculations, right now the settings are for high precision (maybe this should be changed again)
function solve_oneloop_and_project(pslin, D₊s, velocity_conversion, zs; k1dmax = 20, kfilter = 18, reltol = 1.0e-5, initdiv = 20)
    # Step 1: Define everything we need
    ks3d = collect(logrange(1.0e-1, 2 * k1dmax, 200))
    ks1d = collect(logrange(1.0e-1, 2 * k1dmax, 1000))
    qs1d = ks1d ./ velocity_conversion'
    models = (SPTδδ, SPTδθ, SPTθθ)

    # Step 2: Compute the 1-loop spectrum from the linear power spectrum
    sol = solve(
        OneLoopBatchProblem(
            ks3d, models, pslin;
            settings = OneLoopIntegration{eltype(ks3d)}(; integrator = HCubatureJL(; initdiv), batchmode = false)
        );
        reltol
    )

    ps3d = sol.u

    # Step 3: Convert to velocity units
    ps3dvel = [
        CubicSpline(
                (
                    D₊s[i]^2 * pslin.(ks1d) +
                    D₊s[i]^4 * ps3d[1, j].(ks1d)
                ) * velocity_conversion[i]^3, qs1d[:, i]
            )
            for j in eachindex(models), (i, z) in enumerate(zs)
    ]

    # Step 4: Project onto the 1D power spectrum
    return project(ps3dvel, qs1d, velocity_conversion, zs; k1dmax, kfilter, reltol, initdiv)
end

const _ps1d_cache = Dict{NTuple{3, Float64}, Any}()
const _ps1d_lock = ReentrantLock()

function cached_oneloop(use_cache, pslin, As, ns, αs, D₊s, velocity_conversion, zs)
    if use_cache
        key = (round(As; sigdigits = 2), round(ns; sigdigits = 2), round(αs; sigdigits = 2))
        lock(_ps1d_lock) do
            return get!(_ps1d_cache, key) do
                solve_oneloop_and_project(pslin, D₊s, velocity_conversion, zs)
            end
        end
    else
        return solve_oneloop_and_project(pslin, D₊s, velocity_conversion, zs)
    end
end

"""
	T_αβγδ(k, α, β, γ, δ)

Transfer function:
```math
T(k) = (1 - δ)\\left[1 + (α k)^β\\right]^γ + δ
```
"""
T_αβγδ(k, α, β, γ, δ) = (1 - δ) * (1 + (α * k)^β)^γ + δ

"""
	pslin_αβγδ(ps, k, α, β, γ, δ)

Modified linear PS:
```math
P_\\mathrm{lin}(k) = P(k) × T^2(k)
```
"""
pslin_αβγδ(ps, k, α, β, γ, δ) = ps(k) * T_αβγδ(k, α, β, γ, δ)^2

@model function prior_pslin_αβγδ(pslin)
    # Priors on parameters
    α ~ LogUniform(0.09, 10.1)
    β ~ Uniform(0.5, 5.0)
    γ ~ Uniform(-5.0, 0.0)
    δ ~ Uniform(0.0, 1.0)

    ks = logrange(minimum(pslin.t), maximum(pslin.t), 1000)
    pslin_mod = LogSpline(pslin_αβγδ.(Ref(pslin), ks, α, β, γ, δ), ks; extrapolation = ExtrapolationType.Extension)

    return pslin_mod
end

"""    model_αβγδ(zs, pslin, qs1d, P, σ)

Turing model for the Lyα forest 1D power spectrum using the EFT approach in ΛCDM with a ``{α,β,γ,δ}`` paramtrization.
"""
@model function model_αβγδ(
        D₊s, velocity_conversion, pslin, data; F_bar = get_F_bar.(data.zs),
        prior = default_prior(),
    )
    # Priors on transfer function
    pslin_mod ~ to_submodel(prior_pslin_αβγδ(pslin), false)
    # Priors on EFT
    bias ~ to_submodel(get_prior_bias(prior.bias), true)
    nuissance ~ to_submodel(prior_nuissance(prior.nuissance), true)

    ps1d = solve_oneloop_and_project(pslin_mod, D₊s, velocity_conversion, data.zs)

    res = ps1d_eft(
        typeof(bias.α_β),
        data.qs, data.zs, ps1d;
        bias_params = bias,
        nuissance_params = nuissance,
        F_bar = F_bar,
    )

    # Likelihood
    data.P_vec ~ MvNormalFast(vecflattened(res), data.Σ)
    return nothing
end

# """    model_αβγδ_compressed(zs, pslin, qs1d, P, σ)

# Turing model for the Lyα forest 1D power spectrum using the EFT approach in ΛCDM with a ``{α,β,γ,δ}`` paramtrization.
# """
# @model function model_αβγδ_compressed(
#         D₊s, velocity_conversion, pslin, data;
#         F_bar = get_F_bar.(data.zs),
#         # This is the BOSS guess, for DESI or other adapt to more appropriate values
#         initial_guess = (;
#             bias = (;
#                 α_β = -3.0,
#                 γ_β = 1.6,
#                 α_F = 0.022,
#                 γ_F = 5.2,
#                 α_ct = -105.0,
#                 γ_ct = -26.0,
#             ),
#             nuissance = (;
#                 f_SI3 = 0.006,
#                 k_SI3 = 0.02,
#             ),
#         ),
#         fixed_params = (;),
#         fit_LyaSiIII = true, fit_LyaSiII = true,
#         fit_SiII_SiII = true, fit_hcd = true
#     )
#     # Priors on transfer function
#     tmp ~ to_submodel(prior_pslin_αβγδ(pslin), false)
#     pslin_mod, α, β, γ, δ = tmp
#     T = typeof(pslin_mod(1.0))

#     ps1d = solve_oneloop_and_project(pslin_mod, D₊s, velocity_conversion, data.zs)

#     nuissance_bf, bias_bf = let
#         # Let's work in Float64 space here, so if α,... are Dual numbers from ForwardDiff convert the needed quantities
#         ps1d_f64 = map(ps1d) do sol
#             OneDimProjSolution(
#                 sol.retcode, sol.prob,
#                 # I am sorry about this, but when calculating the Hessian of the loglikelihood ForwardDiff wraps the object twice somehow
#                 [CubicSpline(ForwardDiff.value.(ForwardDiff.value.(itp.u)), ForwardDiff.value.(ForwardDiff.value.(itp.t))) for itp in sol.u]
#             )
#         end

#         eft_model = model_1d(ps1d_f64, data; fit_LyaSiIII, fit_LyaSiII, fit_SiII_SiII, fit_hcd, F_bar) | fixed_params # Apply any fixed parameters to the model
#         mle = maximum_likelihood(
#             eft_model,
#             OptimizationOptimJL.NelderMead(),
#             initial_params = InitFromParams(initial_guess), link = false
#         )

#         nuissance_bf = merge(
#             METAL_LYASIIII_OFF, METAL_LYASIII_OFF, METAL_SIIII_SIII_OFF, HCD_OFF, # Default "off" values for all nuissance parameters
#             haskey(mle.params, @varname(nuissance)) ? NamedTuple(mle.params[@varname(nuissance)]) : (;),  # Best-fit values from the MLE
#             get(fixed_params, :nuissance, (;)) # Override with any fixed values provided in the function arguments
#         )

#         bias_bf = merge(
#             haskey(mle.params, @varname(bias)) ? NamedTuple(mle.params[@varname(bias)]) : (;), # Best-fit values from the MLE
#             get(fixed_params, :bias, (;)) # Override with any fixed values provided in the function arguments
#         )

#         LyαTopEFT.NuissanceParameters{Float64}(; nuissance_bf...), LyαTopEFT.BiasParameters{Float64}(; bias_bf...)
#     end

#     res = ps1d_eft(
#         T,
#         data.qs, data.zs, ps1d;
#         bias_params = bias_bf,
#         nuissance_params = nuissance_bf,
#         F_bar = F_bar,
#     )

#     # Likelihood
#     data.P_vec ~ MvNormalFast(vecflattened(res), data.Σ)
#     return nothing
# end

"""
	pslin_ΛCDM(transfer, k, Aₛ, nₛ; kₚ = K_S_PIVOT)

Modified linear PS:
```math
P_\\mathrm{lin}(k) = Aₛ × T(k)^2 × \\left(\\frac{k}{kₚ}\\right)^{nₛ - 1} × 2π^2 / k^3
```
"""
function pslin_ΛαβCDM(T_sq, ks, Aₛ, nₛ, αₛ = 0.0, βₛ = 0.0; kₚ = K_S_PIVOT)
    ys = Aₛ .* T_sq.(ks) .* (ks ./ kₚ) .^ (nₛ .- 1 .+ 0.5 .* αₛ * log.(ks ./ kₚ) .+ 1 ./ 6 .* βₛ * log.(ks ./ kₚ) .^ 2) .* 2 .* π .^ 2 ./ ks .^ 3
    return LogSpline(ys, ks; extrapolation = ExtrapolationType.Extension)
end

function default_prior_ΛαβCDM()
    return (;
        Aₛ1e9 = Uniform(1.0, 3.4),
        nₛ = Uniform(0.7, 1.3),
        αₛ = Uniform(-0.1, 0.1),
        βₛ = Uniform(-0.1, 0.1),
    )
end

@model function get_prior_pslin_ΛαβCDM(T_sq, prior_ΛαβCDM::NamedTuple = default_prior_ΛαβCDM())
    # Priors on parameters
    Aₛ1e9 ~ prior_ΛαβCDM.Aₛ1e9
    nₛ ~ prior_ΛαβCDM.nₛ
    αₛ ~ prior_ΛαβCDM.αₛ
    βₛ ~ prior_ΛαβCDM.βₛ

    Aₛ := Aₛ1e9 * 1.0e-9

    ks = logrange(minimum(T_sq.t), maximum(T_sq.t), 1000)
    pslin = pslin_ΛαβCDM(T_sq, ks, Aₛ, nₛ, αₛ, βₛ)

    return (; pslin, Aₛ, nₛ, αₛ, βₛ)
end


@model function get_prior_pslin_ΛαβCDM(T_sq, prior_ΛαβCDM::AbstractMvNormal)
    # Priors on parameters
    θ ~ prior_ΛαβCDM
    Aₛ1e9 := θ[1]
    nₛ := θ[2]
    αₛ := θ[3]
    βₛ := θ[4]

    Aₛ := Aₛ1e9 * 1.0e-9

    ks = logrange(minimum(T_sq.t), maximum(T_sq.t), 1000)
    pslin = pslin_ΛαβCDM(T_sq, ks, Aₛ, nₛ, αₛ, βₛ)

    return (; pslin, Aₛ, nₛ, αₛ, βₛ)
end

function extract_compressed_parameters(
        pslin, zs, D₊s, velocity_conversion;
        qₚ = 0.009, zₚ = 3.0, factor_min = 0.5, factor_max = 2.0, deg = 2
    )
    i_z = argmin(abs.(zs .- zₚ))

    # The range the parameters should be extracted over
    qₚ_min = qₚ * factor_min
    qₚ_max = qₚ * factor_max
    qs = logrange(qₚ_min, qₚ_max, 100)

    # The values are extracted in velocity space
    pslin_kms(q) = D₊s[i_z]^2 * velocity_conversion[i_z]^3 * pslin(velocity_conversion[i_z] * q)

    # Fit a polynomial to the values in log-log and velocity space
    prob = CurveFitProblem(log.(qs ./ qₚ), log.(pslin_kms.(qs)))
    sol = solve(prob, PolynomialFitAlgorithm(degree = deg))

    # the values are found as the fit coefficients
    Δ2star = exp(sol.u[1]) * qₚ^3 / (2.0 * π^2)
    nstar = sol.u[2]
    αstar = 2.0 * sol.u[3] # factor of 2 taken from https://github.com/igmhub/LaCE/blob/main/lace/cosmo/fit_linP.py
    return Δ2star, nstar, αstar
end

"""
    model_ΛCDM(D₊s, velocity_conversion, pslin, data; F_bar = get_F_bar.(data.zs))

Turing model for the Lyα forest 1D power spectrum using the EFT approach in ΛCDM with variable parameters.
"""
@model function model_ΛαβCDM(
        D₊s, velocity_conversion, T_sq, data; F_bar = get_F_bar.(data.zs),
        prior_ΛαβCDM = default_prior_ΛαβCDM(),
        prior = default_prior(),
    )
    # Priors on transfer function
    param_pslin ~ to_submodel(get_prior_pslin_ΛαβCDM(T_sq, prior_ΛαβCDM), false)
    pslin, Aₛ, nₛ, αₛ, βₛ = param_pslin
    # Priors on EFT
    bias ~ to_submodel(get_prior_bias(prior.bias), true)
    nuissance ~ to_submodel(prior_nuissance(prior.nuissance), true)

    ps1d = solve_oneloop_and_project(pslin, D₊s, velocity_conversion, data.zs)

    res = ps1d_eft(
        typeof(bias.α_β),
        data.qs, data.zs, ps1d;
        bias_params = bias,
        nuissance_params = nuissance,
        F_bar = F_bar,
    )

    # Likelihood
    data.P_vec ~ MvNormalFast(vecflattened(res), data.Σ)

    # Record Δstar, nstar at the Lyman-α scale using Turings observe
    # compressed_params = extract_compressed_parameters(pslin, data.zs, D₊s, velocity_conversion)

    # Δ2star := compressed_params[1]
    # nstar := compressed_params[2]
    # αstar := compressed_params[3]

    # return Δ2star, nstar, αstar
end

function default_prior_ΛαCDM_compressed()
    return (;
        δΔ2star = Uniform(-0.2, 1.0),
        δnstar = Uniform(-0.3, 0.3),
        δαstar = Uniform(-0.5, 0.5),
    )
end

@model function get_prior_compressed(prior::NamedTuple = default_prior_ΛαCDM_compressed())
    δΔ2star ~ prior.δΔ2star
    δnstar ~ prior.δnstar
    δαstar ~ prior.δαstar

    return δΔ2star, δnstar, δαstar
end

@model function get_prior_compressed(prior::AbstractMvNormal)
    θ ~ prior
    δΔ2star := θ[1]
    δnstar := θ[2]
    δαstar := θ[3]

    return δΔ2star, δnstar, δαstar
end

"""
Convert the compressed parameters to the primordial parameters. Conversion taken from arXiv:2604.09407 [astro-ph.CO].
"""
function compressed_to_primordial(
        compressed_params, δ_compressed_params, fid_params, zs, velocity_conversion;
        kₛ = K_S_PIVOT, qₚ = 0.009, zₚ = 3.0
    )
    # Convert cutoffs
    i_z = argmin(abs.(zs .- zₚ))
    kₚ = velocity_conversion[i_z] * qₚ

    Γ = log(kₚ / kₛ)
    Aₛ = fid_params.Aₛ * exp(log(compressed_params[1] / fid_params.Δ2star) - Γ * δ_compressed_params[2] + 1 / 2 * Γ^2 * δ_compressed_params[3])
    nₛ = fid_params.nₛ + δ_compressed_params[2] - Γ * δ_compressed_params[3]
    αₛ = fid_params.αₛ + δ_compressed_params[3]

    return Aₛ, nₛ, αₛ
end

@model function model_compressed(
        D₊s, velocity_conversion, T_sq, data;
        F_bar = get_F_bar.(data.zs), fid_params, use_cache = false,
        prior_compressed = default_prior_ΛαCDM_compressed(),
        prior = default_prior(),
    )
    δ_compressed_params ~ to_submodel(get_prior_compressed(prior_compressed), false)
    δΔ2star, δnstar, δαstar = δ_compressed_params

    Δ2star = fid_params.Δ2star + δΔ2star
    nstar = fid_params.nstar + δnstar
    αstar = fid_params.αstar + δαstar

    primordial_params = compressed_to_primordial([Δ2star, nstar, αstar], δ_compressed_params, fid_params, data.zs, velocity_conversion)
    Aₛ := primordial_params[1]
    nₛ := primordial_params[2]
    αₛ := primordial_params[3]

    ks = logrange(minimum(T_sq.t), maximum(T_sq.t), 1000)
    pslin = pslin_ΛαβCDM(T_sq, ks, Aₛ, nₛ, αₛ)

    # Priors on EFT
    bias ~ to_submodel(get_prior_bias(prior.bias), true)
    nuissance ~ to_submodel(prior_nuissance(prior.nuissance), true)

    ps1d = cached_oneloop(use_cache, pslin, Aₛ, nₛ, αₛ, D₊s, velocity_conversion, data.zs)

    res = ps1d_eft(
        typeof(bias.α_β),
        data.qs, data.zs, ps1d;
        bias_params = bias,
        nuissance_params = nuissance,
        F_bar = F_bar,
    )

    # Likelihood
    data.P_vec ~ MvNormal(vecflattened(res), data.Σ)
    data.P_vec ~ MvNormalFast(vecflattened(res), data.Σ)
end

"""
    NuissanceParameters(; nt::NamedTuple)
    BiasParameters(; nt::NamedTuple)

Construct the parameter struct from a (possibly larger) NamedTuple, e.g. from
`NamedTuple(mle.params[@varname(nuissance)])`, dropping any keys that are not
fields of the struct (such as the sampled `log_f_*` variables, whose `f_*`
counterparts are stored as deterministic values in the chain).
"""
function filter_nt(::Type{S}, nt::NamedTuple) where {S}
    ks = Tuple(k for k in keys(nt) if k in fieldnames(S))
    return NamedTuple{ks}(nt)
end

function NuissanceParameters(nt::NamedTuple)
    filtered = filter_nt(NuissanceParameters, nt)
    T = promote_type(typeof.(values(filtered))...)
    return NuissanceParameters{T}(; filtered...)
end

function BiasParameters(nt::NamedTuple)
    filtered = filter_nt(BiasParameters, nt)
    T = promote_type(typeof.(values(filtered))...)
    return BiasParameters{T}(; filtered...)
end

# Taken from https://github.com/JuliaStats/Distributions.jl/issues/1964
function MvNormalFast(μ::AbstractVector{<:Real}, Σ::AbstractPDMat{<:Real})
    R = Base.promote_eltype(μ, Σ)
    return MvNormal{R, typeof(Σ), typeof(μ)}(μ, Σ)
end

export BiasParameters, NuissanceParameters, model_1d, model_αβγδ, model_αβγδ_compressed, ps1d_eft, ps1d_eft!, solve_oneloop_and_project
end
