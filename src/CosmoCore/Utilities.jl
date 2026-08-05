# ============================================================================ #
# Power Spectrum Variance
# ============================================================================ #

"""
    σ2_kernel(q, ps)

Integrand for power spectrum variance σ².

# Arguments
- `q`: Wave number
- `ps::PowerSpectrum`: Linear power spectrum

# Returns
1/(2π²) q² P_L(q)
"""
function σ2_kernel(q, ps)
    return 1 / (2π^2) * q^2 * ps(q)
end

"""
    σ2(ps; q_min, q_max, integrator)

Compute variance of density field σ² = ∫ dq/(2π²) q² P_L(q).

# Arguments
- `ps::PowerSpectrum`: Linear power spectrum

# Keyword Arguments
- `q_max`: Maximum wave number (default: `DEFAULT_Q_MAX`)
- `q_min`: Minimum wave number (default: `DEFAULT_Q_MIN`)
- `integrator`: Integration method (default: `GaussLegendre()`)

# Returns
Variance σ².
"""
function σ2(
        ps;
        q_max::Real = DEFAULT_Q_MAX,
        q_min::Real = DEFAULT_Q_MIN,
        integrator = GaussLegendre(),
    )
    domain = (q_min, q_max)
    prob = IntegralProblem((u, p) -> σ2_kernel(u..., p), domain, ps)
    return solve(prob, integrator).u
end

# ============================================================================ #
# Displacement Variance
# ============================================================================ #

"""
    σ2_d_kernel(logq, ps)

Integrand for displacement variance σ²_d in log-space.

# Arguments
- `logq`: Log₁₀ of wave number
- `ps::PowerSpectrum`: Linear power spectrum

# Returns
1/(6π²) ln(10) q P_L(q)
"""
function σ2_d_kernel(logq, ps::PowerSpectrum)
    q = exp10(logq)
    return 1 / (6π^2) * log(10) * q * ps(q)
end

"""
    σ2_d(ps; q_min, q_max, integrator)

Compute displacement variance σ²_d = ∫ dq/(6π²) P_L(q).

Used for IR-safe one-loop calculations.

# Arguments
- `ps::PowerSpectrum`: Linear power spectrum

# Keyword Arguments
- `q_max`: Cutoff wave number (default: `DEFAULT_Q_MAX`)
- `q_min`: Minimum wave number (default: `DEFAULT_Q_MIN`)
- `integrator`: Integration method (default: `GaussLegendre()`)

# Returns
Displacement variance σ²_d.
"""
function σ2_d(
        ps::PowerSpectrum;
        q_max::Real = DEFAULT_Q_MAX,
        q_min::Real = DEFAULT_Q_MIN,
        integrator = GaussLegendre(),
    )
    domain = (log10(q_min), log10(q_max))
    prob = IntegralProblem((u, p) -> σ2_d_kernel(u..., p), domain, ps)
    return solve(prob, integrator).u
end

# ============================================================================ #
# Power Spectrum Rescaling
# ============================================================================ #

"""
    ps_rescaled(ps, z; D₊, power)

Rescale power spectrum to redshift z using growth factor.

# Arguments
- `ps::PowerSpectrum`: Linear power spectrum at z=0
- `z`: Target redshift

# Keyword Arguments
- `D₊`: Growth factor function (default: `D₊_EdS`)
- `power`: Exponent for growth factor (default: 2 for P(k) ∝ D₊²)

# Returns
Rescaled power spectrum P(k,z) = D₊(z)^power × P_L(k,0).
"""
function ps_rescaled(ps::PowerSpectrum, z; D₊::Function = D₊_EdS, power::Int = 2)
    D_pow = D₊(z)^power
    return isone(D_pow) ? ps : (k) -> D_pow * ps(k)
end

# ============================================================================ #
# Integration Domain Setup
# ============================================================================ #

"""
    integration_domains(k, μ_integration, int)

Determine integration domains for one-loop SPT integrals.

Optionally splits domains around q=k singularity for IR-safe calculations.

# Arguments
- `k`: External wave number
- `μ_integration`: Include angular integration in domains
- `int::OneLoopSPTIntegration`: Integration settings

# Returns
Tuple of domain bounds: `((lower_bounds, upper_bounds), ...)`.
Domains are in log10(q) space. When split, returns two domains.
"""
function integration_domains(
        k::T, μ_integration::Bool, int::OneLoopIntegration{T}
    ) where {T <: Real}
    qmin, qmax = int.qrange

    # Single domain: full q-range in log10-space
    if !int.splitdomains || (k <= qmin || k >= qmax)
        domain = if μ_integration
            ([log10(qmin), -one(T)], [log10(qmax), one(T)])
        else
            ([log10(qmin)], [log10(qmax)])
        end
        return (domain,)
    else
        # Split domains around q=k singularity with relative exclusion window
        ϵ = DEFAULT_ϵ_REL * k

        if μ_integration
            return (
                ([log10(qmin), -one(T)], [log10(k - ϵ), one(T)]),
                ([log10(k + ϵ), -one(T)], [log10(qmax), one(T)]),
            )
        else
            return (([log10(qmin)], [log10(k - ϵ)]), ([log10(k + ϵ)], [log10(qmax)]))
        end
    end
end


"""
    hampel_filter_mask(data; window = 5, threshold = 2.5)

Hampel filter based outlier detection. Returns the mask of outliers.
"""
function hampel_filter_mask(data; window = 5, threshold = 2.5)
    N = length(data)
    good_mask = trues(N)
    halfwin = (window - 1) ÷ 2

    # Skip edges, process interior
    for i in (halfwin + 1):(N - halfwin)
        # View avoids copy
        local_data = @view data[(i - halfwin):(i + halfwin)]
        m = median(local_data)
        md = mad(local_data, normalize = false)  # consistent scale

        good_mask[i] = abs(data[i] - m) ≤ threshold * md
    end

    return good_mask
end
