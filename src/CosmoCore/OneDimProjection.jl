# ============================================================================ #
# Type Definitions
# ============================================================================ #

"""
    OneDimProjProblem{T, M, PS}

Single-k 1D projection integral problem.

# Fields
- `k::T`: External wave number
- `model::M`: Model to decide which projection kernel to use (SPTδδ -> I0, SPTδθ -> I2, SPTθθ -> I4)
- `filterscale::T`: Gaussian filter scale
- `qmax::T`: Upper integration cutoff
- `ps::PS`: Linear power spectrum P_L(q)
"""
struct OneDimProjProblem{T <: Real, M <: AbstractModel, PS <: DataInterpolations.AbstractInterpolation}
    k::T
    model::M
    filterscale::T
    qmax::T
    ps::PS
end

"""
    OneDimProjProblem(k, model, ps; qmax, filterscale)

Construct a `OneDimProjProblem` with floating-point normalization.

# Arguments
- `k`: External wave number
- `model::AbstractModel`: Model type (e.g. `SPTδδ`, `SPTδθ`, `SPTθθ`)
- `ps`: Linear power spectrum P_L(q)

# Keyword Arguments
- `qmax`: Upper integration cutoff (default: `DEFAULT_Q_MAX`)
- `filterscale`: Gaussian filter scale (default: `DEFAULT_Q_MAX`)
"""
function OneDimProjProblem(
        k, model, ps; qmax = DEFAULT_Q_MAX, filterscale = DEFAULT_Q_MAX
    )
    T = typeof(float(k))
    return OneDimProjProblem(T(k), model, T(filterscale), T(qmax), ps)
end

"""
    OneDimProjBatchProblem{T, M, PS}

Batch 1D projection integrals over multiple k-modes.

# Fields
- `ks::Vector{T}`: k grid
- `models::M`: Collection of models (e.g. `(SPTδδ, SPTδθ, SPTθθ)`)
- `filterscale::T`: Gaussian filter scale
- `qmax::T`: Upper integration cutoff
- `pss::Vector{PS}`: Power spectra, one per model
"""
struct OneDimProjBatchProblem{T <: Real, M, PS <: DataInterpolations.AbstractInterpolation}
    ks::Vector{T}
    models::M
    pss::Vector{PS}

    filterscale::T
    qmax::T

    function OneDimProjBatchProblem(
            ks::Vector{T}, models::M, pss::Vector{PS}, filterscale::T, qmax::T
        ) where {T <: Real, PS <: DataInterpolations.AbstractInterpolation, M}
        # Validation
        !isempty(ks) || throw(ArgumentError("ks cannot be empty"))
        all(>(0), ks) || throw(ArgumentError("All k values must be positive"))
        !isempty(models) || throw(ArgumentError("models cannot be empty"))

        !isempty(pss) || throw(ArgumentError("pss cannot be empty"))
        length(pss) == length(models) || throw(
            ArgumentError(
                "Size of pss ($(length(pss))) must match size of models ($(length(models)))",
            ),
        )

        return new{T, M, PS}(ks, models, pss, filterscale, qmax)
    end
end

"""
    OneDimProjBatchProblem(ks, pss; models, qmax, filterscale)

Construct a batch 1D projection problem.

# Arguments
- `ks`: Wave numbers
- `pss`: Linear power spectrum/spectra (scalar or `Vector` of length `length(models)`)

# Keyword Arguments
- `models`: Model types to compute (default: `(SPTδδ, SPTδθ, SPTθθ)`)
- `qmax`: Upper integration cutoff (default: `DEFAULT_Q_MAX`)
- `filterscale`: Gaussian filter scale (default: `DEFAULT_Q_MAX`)
"""
function OneDimProjBatchProblem(
        ks, pss; models = (SPTδδ, SPTδθ, SPTθθ), qmax = DEFAULT_Q_MAX, filterscale = DEFAULT_Q_MAX
    )
    T = promote_type(eltype(ks), eltype(filterscale), eltype(qmax))

    # Ensure proper inputs
    models = _tuple(models)
    ks = T.(_vec(ks))
    filterscale = T(filterscale)
    qmax = T(qmax)
    pss = if pss isa Vector
        pss
    else
        fill(pss, length(models))
    end

    return OneDimProjBatchProblem(ks, models, pss, filterscale, qmax)
end

function Base.show(io::IO, ::MIME"text/plain", prob::OneDimProjProblem)
    println(io, "OneDimProjProblem")
    println(io, "  k:           $(prob.k)")
    println(io, "  model:       $(prob.model)")
    println(io, "  filterscale: $(prob.filterscale)")
    return print(io, "  qmax:        $(prob.qmax)")
end

function Base.show(io::IO, ::MIME"text/plain", prob::OneDimProjBatchProblem)
    println(io, "OneDimProjBatchProblem")
    println(io, "  k-grid:      $(size(prob.ks))")
    println(io, "  models:      $(prob.models)")
    println(io, "  filterscale: $(prob.filterscale)")
    return print(io, "  qmax:        $(prob.qmax)")
end

"""
    OneDimProjSolution{T, P}

Solution container for batch 1D projection integrals.

# Fields
- `retcode`: SciML return code indicating success/failure
- `prob::P`: Original problem specification
- `u::Array{I}`: Solution for each model as an interpolation over k
"""
struct OneDimProjSolution{I <: DataInterpolations.AbstractInterpolation, P <: OneDimProjBatchProblem}
    retcode::SciMLBase.ReturnCode.T
    prob::P
    u::Array{I}
end

function Base.show(io::IO, ::MIME"text/plain", sol::OneDimProjSolution)
    n_mod = size(sol.u)
    println(io, "OneDimProjSolution")
    println(io, "  Status:      $(sol.retcode)")
    return print(io, "  Models:      $n_mod ($(sol.prob.models))")
end

# ============================================================================ #
# Kernel Definitions
# ============================================================================ #

"""
    evaluate_projection_kernel(model, logq, filterscale, k, ps)

Evaluate 1D projection kernel in log10-space.

# Arguments
- `model::AbstractModel`: Model type determining the kernel shape
  (SPTδδ -> q² W(q), SPTδθ -> k² W(q), SPTθθ -> k⁴/q² W(q))
- `logq`: Log10 of wave number q
- `filterscale`: Scale of Gaussian filter (h/Mpc)
- `k`: External wave number (h/Mpc)
- `ps`: Linear power spectrum P_L(q)

# Returns
Kernel value (without prefactor).

# Notes
- Uses `exp10(logq)` for log-space integration
- Gaussian filter W(q) = exp(-(q/filterscale)²)
"""
@inline function evaluate_projection_kernel(model::AbstractModel, _, _, _, _)
    return error("Kernel not implemented for model type $(typeof(model))")
end

@inline function evaluate_projection_kernel(
        ::SPTModel{δδCorr}, logq, filterscale, _, ps
    )
    q = exp10(logq)
    return q * q * exp(-(q / filterscale)^2) * ps(q)
end

@inline function evaluate_projection_kernel(
        ::SPTModel{δθCorr}, logq, filterscale, k, ps
    )
    q = exp10(logq)
    return q * k^2 / q * exp(-(q / filterscale)^2) * ps(q)
end

@inline function evaluate_projection_kernel(
        ::SPTModel{θθCorr}, logq, filterscale, k, ps
    )
    q = exp10(logq)
    return q * k^4 / q^3 * exp(-(q / filterscale)^2) * ps(q)
end

# ============================================================================ #
# Solver Definitions
# ============================================================================ #

"""
    solve(prob::OneDimProjProblem; kwargs...)

Solve 1D projection integral for a single k-mode.

# Arguments
- `prob::OneDimProjProblem`: Problem specification

# Keyword Arguments
- `integrator`: Integration method (default: `QuadGKJL()`)
- `reltol`: Relative tolerance (default: `DEFAULT_ϵ_REL`)
- `abstol`: Absolute tolerance (default: `DEFAULT_ϵ_ABS`)

# Returns
Projected 1D integral value.

# Notes
- Integration is performed over `log10(q)` from `log10(k)` to `log10(qmax)`
- Kernel shape is determined by `prob.model`
"""
function CommonSolve.solve(prob::OneDimProjProblem; kwargs...)
    # Integration parameters
    domain = (log10(prob.k), log10(prob.qmax))

    # Construct problem, by unpacking parameters into the integrand closure
    int_prob = IntegralProblem(
        (logq, p) ->
        evaluate_projection_kernel(prob.model, logq, p.filterscale, p.k, p.ps),
        domain,
        prob,
    )

    # Allow overriding integrator and tolerances via kwargs
    integrator = get(kwargs, :integrator, QuadGKJL())
    reltol = get(kwargs, :reltol, DEFAULT_ϵ_REL)
    abstol = get(kwargs, :abstol, DEFAULT_ϵ_ABS)

    return solve(int_prob, integrator; reltol = reltol, abstol = abstol).u
end

"""
    solve(prob::OneDimProjBatchProblem; kwargs...)

Solve 1D projection integrals for multiple k-modes and models.

# Arguments
- `prob::OneDimProjBatchProblem`: Batch problem specification

# Returns
`OneDimProjSolution` with solution array of shape `[model, k]`.

# Notes
- Parallelizes over all `(model, k)` combinations using `Threads.@threads`
- Each combination constructs and solves a `OneDimProjProblem`
"""
function CommonSolve.solve(prob::OneDimProjBatchProblem; kwargs...)
    # Generate all task combinations for parallelization
    n_mod = length(prob.models)
    n_k = length(prob.ks)

    tasks = CartesianIndices((n_mod, n_k))

    RT = typeof(prob.pss[1](prob.ks[1]))

    # Pre-allocate result array: [projection, k]
    result = zeros(RT, n_mod, n_k)

    Threads.@threads for idx in tasks
        i_mod, i_k = Tuple(idx)

        # Extract parameters for this combination
        k = prob.ks[i_k]
        model = prob.models[i_mod]
        ps = prob.pss[i_mod]

        single_prob = OneDimProjProblem(k, model, ps; filterscale = prob.filterscale, qmax = prob.qmax)
        result[i_mod, i_k] = solve(single_prob; kwargs...)
    end

    # Create interpolations over k for each projection
    itps = [CubicSpline(result[i, :], prob.ks) for i in eachindex(prob.models)]

    return OneDimProjSolution(SciMLBase.ReturnCode.Success, prob, itps)
end
