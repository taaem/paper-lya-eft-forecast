# ============================================================================ #
# Type Definitions
# ============================================================================ #

"""
    OneLoopIntegration{T, I}

Integration configuration for one-loop SPT calculations.

# Fields
- `qrange::Tuple{T,T}`: Integration range
- `splitdomains::Bool`: Split integration domains at singularities
- `integrator::I`: Integration algorithm (from Integrals.jl)

# Type Parameters
- `T<:Real`: Numeric type for integration bounds and tolerances
- `I`: Integrator type from Integrals.jl
"""
struct OneLoopIntegration{T <: Real, I}
    qrange::Tuple{T, T}
    splitdomains::Bool
    batchmode::Bool
    integrator::I

    # Inner constructor with validation
    function OneLoopIntegration(
            qrange::Tuple{T, T}, splitdomains::Bool, batchmode::Bool, integrator::I
        ) where {T <: Real, I}
        q_min, q_max = qrange
        q_min > 0 || throw(ArgumentError("q_min must be positive, got $q_min"))
        q_max > q_min ||
            throw(ArgumentError("q_max must exceed q_min, got q_max=$q_max, q_min=$q_min"))

        return new{T, I}(qrange, splitdomains, batchmode, integrator)
    end
end

function Base.show(io::IO, ::MIME"text/plain", int::OneLoopIntegration)
    println(io, "OneLoopIntegration")
    println(io, "  range:       ($(int.qrange[1]), $(int.qrange[2]))")
    println(io, "  split domains: $(int.splitdomains)")
    println(io, "  batch mode: $(int.batchmode)")
    return print(io, "  integrator:    $(int.integrator)")
end

"""
    OneLoopIntegration(; kwargs...)

Construct integration settings of type T with defaults from Globals.jl.

# Keyword Arguments
- `qrange`: Range of loop integrals (default: (`DEFAULT_Q_MIN`, `DEFAULT_Q_MAX`))
- `splitdomains`: Split domains at q=k (default: `false`)
- `batchmode`: Batch mode (default: `false`)
- `integrator`: Integration method (default: `HCubatureJL(; initdiv = 20)`)
"""
function OneLoopIntegration{T}(;
        qrange = T.((DEFAULT_Q_MIN, DEFAULT_Q_MAX)),
        splitdomains = false,
        batchmode = false,
        integrator = HCubatureJL(; initdiv = 20),
    ) where {T}
    return OneLoopIntegration(qrange, splitdomains, batchmode, integrator)
end

"""
    OneLoopProblem{T, PS, M, D, O}

Single k-mode one-loop calculation problem.

# Fields
- `k::T`: External wave number (h/Mpc)
- `ps::PS`: Linear matter power spectrum P_L(k)
- `model::M`: Model type (e.g. `SPTδδ`, `SPTδθ`, `SPTθθ`)
- `diagram::D`: Diagram contribution (P13μ, P22μ, or CombinedD)
- `settings::O`: Integration settings

# Type Parameters
- `T<:Real`: Numeric type for wave number
- `PS<:PowerSpectrum`: Power spectrum type
- `M<:AbstractModel`: Model type
- `D<:AbstractDiagram`: Diagram type
- `O<:OneLoopIntegration`: Integration settings type
"""
struct OneLoopProblem{
        T <: Real,
        PS <: DataInterpolations.AbstractInterpolation{T},
        M <: AbstractModel,
        D <: AbstractDiagram,
        O <: OneLoopIntegration{T},
    }
    k::T
    model::M
    ps::PS
    diagram::D
    settings::O

    # Inner constructor with validation
    function OneLoopProblem(
            k::T, model::M, ps::PS, diagram::D, settings::O
        ) where {
            T <: Real,
            PS <: DataInterpolations.AbstractInterpolation{T},
            M <: AbstractModel,
            D <: AbstractDiagram,
            O <: OneLoopIntegration{T},
        }
        k > 0 || throw(ArgumentError("k must be positive, got $k"))
        return new{T, PS, M, D, O}(k, model, ps, diagram, settings)
    end
end

function Base.show(io::IO, ::MIME"text/plain", prob::OneLoopProblem)
    println(io, "OneLoopProblem")
    println(io, "  k:           $(prob.k) h/Mpc")
    println(io, "  model:       $(prob.model)")
    println(io, "  diagram:     $(prob.diagram)")
    return print(io, "  ps:          $(prob.ps)")
end

"""
    OneLoopProblem(k, ps, model; diagram, settings)

Construct a single-mode one-loop problem.

# Arguments
- `k`: External wave number
- `ps`: Linear power spectrum P_L(k)
- `model::AbstractModel`: Model type (e.g. `SPTδδ`, `SPTδθ`, `SPTθθ`)

# Keyword Arguments
- `diagram`: Diagram type (default: `CombinedD`)
- `settings`: Integration settings (default: `OneLoopIntegration()`)
"""
function OneLoopProblem(
        k, model, ps; diagram = CombinedD, settings = OneLoopIntegration{Float64}()
    )
    T = eltype(ps.u)

    s = OneLoopIntegration(
        T.(settings.qrange), settings.splitdomains,
        settings.batchmode, settings.integrator
    )

    return OneLoopProblem(T(k), model, ps, diagram, s)
end

"""
    OneLoopBatchProblem{T, PS, M, D}

Batch calculation of one-loop SPT for multiple k-modes, power spectra, and models.

# Fields
- `ks::Vector{T}`: External wave numbers
- `models::M`: Collection of model types
- `pss::Vector{PS}`: Linear power spectra (at z=0)
- `diagrams::D`: Collection of diagram contributions to compute
- `settings::OneLoopIntegration{T}`: Integration settings

# Type Parameters
- `T<:Real`: Numeric type for wave numbers
- `PS<:PowerSpectrum`: Power spectrum type
- `M`: Collection of model types
- `D`: Collection of diagram types
"""
struct OneLoopBatchProblem{T <: Real, PS <: DataInterpolations.AbstractInterpolation{T}, M, D}
    ks::Vector{T}
    models::M
    pss::Vector{PS}
    diagrams::D
    settings::OneLoopIntegration{T}

    # Inner constructor with validation
    function OneLoopBatchProblem(
            ks::Vector{T},
            models::M,
            pss::Vector{PS},
            diagrams::D,
            settings::OneLoopIntegration{T},
        ) where {T <: Real, PS <: DataInterpolations.AbstractInterpolation, M, D}
        # Validation
        all(>(0), ks) || throw(ArgumentError("All k values must be positive"))
        !isempty(ks) || throw(ArgumentError("ks cannot be empty"))
        !isempty(models) || throw(ArgumentError("models cannot be empty"))
        !isempty(pss) || throw(ArgumentError("pss cannot be empty"))
        !isempty(diagrams) || throw(ArgumentError("diagrams cannot be empty"))

        return new{T, PS, M, D}(ks, models, pss, diagrams, settings)
    end
end

function Base.show(io::IO, ::MIME"text/plain", prob::OneLoopBatchProblem)
    println(io, "OneLoopBatchProblem")
    println(io, "  k-modes:      $(length(prob.ks)) (range: $(extrema(prob.ks)) h/Mpc)")
    println(io, "  Models:       $(prob.models)")
    println(io, "  Diagrams:     $(prob.diagrams)")
    return print(io, "  PSs:          $(length(prob.pss))")
end

"""
    OneLoopBatchProblem(ks, models, pss; diagrams, settings)

Construct a batch SPT problem for multiple k-modes, models, and power spectra.

# Arguments
- `ks`: Wave numbers
- `models`: Model type(s) (e.g. `SPTδδ`, or `(SPTδδ, SPTδθ, SPTθθ)`)
- `pss`: Linear power spectrum/spectra

# Keyword Arguments
- `diagrams`: Diagrams to compute (default: `(P13μ, P22μ)`)
- `settings`: Integration settings (default: `OneLoopIntegration{T}()`)
"""
function OneLoopBatchProblem(
        ks, models, pss; diagrams = [P13μ, P22μ], settings = OneLoopIntegration{Float64}()
    )
    # Ensure vector inputs
    pss = _vec(pss)
    T = eltype(first(pss).u)

    models = _tuple(models)
    ks = T.(_vec(ks))
    diagrams = _tuple(diagrams)

    s = OneLoopIntegration(
        T.(settings.qrange), settings.splitdomains,
        settings.batchmode, settings.integrator
    )

    return OneLoopBatchProblem(ks, models, pss, diagrams, s)
end

"""
    OneLoopSolution{T, I, P}

Solution container for batch one-loop SPT calculations.

# Fields
- `retcode`: SciML return code indicating success/failure
- `prob::P`: Original problem specification
- `u::Array{I}`: Solution array of shape `[ps_func, model]` holding interpolations over k

# Type Parameters
- `T<:Real`: Numeric type of solution values
- `I<:DataInterpolations.AbstractInterpolation{T}`: Interpolation type for solution slices
- `P<:OneLoopBatchProblem`: Problem type
"""
struct OneLoopSolution{I <: DataInterpolations.AbstractInterpolation, P <: OneLoopBatchProblem}
    retcode::SciMLBase.ReturnCode.T
    prob::P
    u::Array{I}
end

function Base.show(io::IO, ::MIME"text/plain", sol::OneLoopSolution)
    n_ps, n_mod = size(sol.u)
    println(io, "OneLoopSolution")
    println(io, "  Status:        $(sol.retcode)")
    println(io, "  Power spectra: $n_ps")
    return print(io, "  Models:        $n_mod")
end

# ============================================================================ #
# Kernel Definitions
# ============================================================================ #

"""
    diagram_prefactor(diagram, model, k, ps)

Compute prefactor for a one-loop diagram integral.

# Arguments
- `diagram::AbstractDiagram`: Diagram type (`P13μ`, `P13`, `P22μ`)
- `model::AbstractModel`: Model type (e.g. `SPTδδ`, `SPTδθ`, `SPTθθ`)
- `k`: External wave number (h/Mpc)
- `ps`: Linear power spectrum P_L(k)

# Returns
Prefactor including geometric factors and normalization.

# Note
Includes log(10) factor from log-space integration over q.
"""
function diagram_prefactor(diagram::AbstractDiagram, model::AbstractModel, _, _)
    return error(
        "Prefactor not implemented for diagram $(typeof(diagram)) and model $(typeof(model))",
    )
end

# ---------------------------------------------------------------------------- #
# P13μ Prefactors
# ---------------------------------------------------------------------------- #

# Precompute common factors for better performance
const _P13μ_BASE_FACTOR = 3 * 2π * log(10) / (2π)^3

@inline Base.@propagate_inbounds function diagram_prefactor(
        ::P13µDiag, ::SPTModel{δδCorr}, k, ps
    )
    return _P13μ_BASE_FACTOR * ps(k) / 63  # Simplified: 2/126 = 1/63
end

@inline Base.@propagate_inbounds function diagram_prefactor(
        ::P13µDiag, ::SPTModel{δθCorr}, k, ps
    )
    return _P13μ_BASE_FACTOR * ps(k) * k^2 / 63
end

@inline Base.@propagate_inbounds function diagram_prefactor(
        ::P13µDiag, ::SPTModel{θθCorr}, k, ps
    )
    return _P13μ_BASE_FACTOR * ps(k) * k^2 / 21  # Simplified: 2/42 = 1/21
end

# ---------------------------------------------------------------------------- #
# P22μ Prefactors
# ---------------------------------------------------------------------------- #

const _P22μ_BASE_FACTOR = 2 * 2π * log(10) / (2π)^3

@inline Base.@propagate_inbounds function diagram_prefactor(
        ::P22µDiag, ::SPTModel, k, ps
    )
    return _P22μ_BASE_FACTOR * k^4 / 196
end

# ---------------------------------------------------------------------------- #
# P13 Prefactors
# ---------------------------------------------------------------------------- #

const _P13_BASE_FACTOR = 2 * 3 * 2π * log(10) / (2π)^3

@inline Base.@propagate_inbounds function diagram_prefactor(
        ::P13Diag, ::SPTModel{δδCorr}, k, ps
    )
    return _P13_BASE_FACTOR * ps(k) / 1512
end

"""
    evaluate_kernel(diagram, model, logq, μ, k, ps)

Evaluate one-loop kernel integrand in log10-space.

# Arguments
- `diagram::AbstractDiagram`: Diagram type
- `model::AbstractModel`: Model type (e.g. `SPTδδ`, `SPTδθ`, `SPTθθ`)
- `logq`: Log10 of loop momentum magnitude
- `μ`: Cosine of angle between k and q
- `k`: External wave number (h/Mpc)
- `ps`: Linear power spectrum P_L(k)

# Returns
Kernel value (without prefactor). Prefactor applied separately via `diagram_prefactor`.

# Performance Notes
- Marked `@inline` for hot loop optimization
- Uses `@propagate_inbounds` for performance in tight loops
- Power spectrum calls may dominate computation time
"""
@inline function evaluate_kernel(
        diagram::AbstractDiagram, model::AbstractModel, _, _, _, _
    )
    return error(
        "Kernel not implemented for diagram $(typeof(diagram)) and model $(typeof(model))",
    )
end

# ---------------------------------------------------------------------------- #
# P13μ Kernels
# ---------------------------------------------------------------------------- #

@inline Base.@propagate_inbounds function evaluate_kernel(
        ::P13µDiag, ::SPTModel{δδCorr}, logq, μ, k, ps
    )
    q = exp10(logq)
    return q *
        (
        (
            -21 * k^6 * μ^2 +
                k^2 * q^4 * (10 + -1 * (59 * μ^2) + 28 * μ^4) +
                2 * k^4 * q^2 * (5 + -1 * (22 * μ^2) + 38 * μ^4)
        ) * ps(q)
    ) *
        ((k^2 + q^2)^2 + -1 * (4 * k^2 * q^2 * μ^2))^-1
end

@inline Base.@propagate_inbounds function evaluate_kernel(
        ::P13µDiag, ::SPTModel{δθCorr}, logq, μ, k, ps
    )
    q = exp10(logq)
    return q * (
        (
            (
                -21 * k^4 * μ^2 +
                    q^4 * (2 + -1 * (43 * μ^2) + 20 * μ^4) +
                    2 * k^2 * q^2 * (1 + -1 * (14 * μ^2) + 34 * μ^4)
            ) * ps(q)
        ) * ((k^2 + q^2)^2 + -1 * (4 * k^2 * q^2 * μ^2))^-1
    )
end

@inline Base.@propagate_inbounds function evaluate_kernel(
        ::P13µDiag, ::SPTModel{θθCorr}, logq, μ, k, ps
    )
    q = exp10(logq)

    return q * (
        -(
            (
                7 * k^4 * μ^2 +
                    2 * k^2 * q^2 * (1 + 2 * μ^2 + -1 * (10 * μ^4)) +
                    q^4 * (2 + 9 * μ^2 + -1 * (4 * μ^4))
            ) * ps(q)
        ) * ((k^2 + q^2)^2 + -1 * (4 * k^2 * q^2 * μ^2))^-1
    )
end

# ---------------------------------------------------------------------------- #
# P22μ Kernels
# ---------------------------------------------------------------------------- #

@inline Base.@propagate_inbounds function evaluate_kernel(
        ::P22µDiag, ::SPTModel{δδCorr}, logq, μ, k, ps
    )
    q = exp10(logq)

    qk_sp = k^2 + q^2 - 2k * q * μ
    qk_sp = max(qk_sp, zero(qk_sp))
    iszero(qk_sp) && return zero(qk_sp)

    return q * (7 * k * μ + q * (3 + -1 * (10 * μ^2)))^2 * ps(q) * ps(sqrt(qk_sp)) / qk_sp^2
end

@inline Base.@propagate_inbounds function evaluate_kernel(
        ::P22µDiag, ::SPTModel{δθCorr}, logq, μ, k, ps
    )
    q = exp10(logq)

    qk_sp = k^2 + q^2 - 2k * q * μ
    qk_sp = max(qk_sp, zero(qk_sp))
    iszero(qk_sp) && return zero(qk_sp)

    return q * (
        (7 * k * μ + q * (3 - 10 * μ^2)) *
            (7 * k * μ - q * (1 + 6 * μ^2)) *
            ps(q) *
            ps(sqrt(qk_sp))
    ) / qk_sp^2
end

@inline Base.@propagate_inbounds function evaluate_kernel(
        ::P22µDiag, ::SPTModel{θθCorr}, logq, μ, k, ps
    )
    q = exp10(logq)

    qk_sp = k^2 + q^2 - 2k * q * μ
    qk_sp = max(qk_sp, zero(qk_sp))
    iszero(qk_sp) && return zero(qk_sp)

    return q * ((7 * k * μ - q * (1 + 6 * μ^2))^2 * ps(q) * ps(sqrt(qk_sp))) / qk_sp^2
end

# ---------------------------------------------------------------------------- #
# P13 Kernels (μ-integrated)
# ---------------------------------------------------------------------------- #

@inline Base.@propagate_inbounds function evaluate_kernel(
        ::P13Diag, ::SPTModel{δδCorr}, logq, _, k, ps
    )
    q = exp10(logq)

    t1 = 12.0 * k^4 / q^4
    t2 = -158.0 * k^2 / q^2
    t3 = -42.0 * q^2 / k^2
    t4 = 100.0
    t5 = 3 * (k^2 - q^2)^3 * (2 * k^2 + 7 * q^2) / k^3 / q^5 * log(abs(k - q) / (k + q))
    return q^3 * ps(q) * (t1 + t2 + t3 + t4 + t5)
end

"""
    diagram_UV_P13(model, k, ps)

Compute UV (high-q) contribution to the P13 diagram.

Required for IR-safe P13 calculation after domain splitting.

# Arguments
- `model::AbstractModel`: Model type (e.g. `SPTδδ`)
- `k`: External wave number (h/Mpc)
- `ps`: Linear power spectrum P_L(k)

# Returns
UV contribution P13UV(k).
"""
function diagram_UV_P13(model::AbstractModel, _, _)
    throw(ArgumentError("P13 UV contribution not implemented for $(typeof(model))"))
end

@inline function diagram_UV_P13(::SPTModel{δδCorr}, k::T, ps) where {T <: Real}
    return T(-61 / 210) * k^2 * σ2_d(ps)
end


# ============================================================================ #
# Solver Definitions
# ============================================================================ #

function CommonSolve.solve(prob::OneLoopProblem{T}; kwargs...) where {T <: Real}
    if prob.diagram isa CombinedDiag
        return _solve_combined(prob; kwargs...)
    elseif prob.diagram isa P13Diag
        throw(ArgumentError("P13 diagram calculation not yet implemented separately"))
    else
        return _solve_single(prob; kwargs...)
    end
end

"""
    _solve_combined(prob)

Compute combined P13μ + P22μ contribution.

# Arguments
- `prob::OneLoopProblem`: Problem with `diagram = CombinedD`

# Returns
P13(k) + P22(k)
"""
function _solve_combined(prob::OneLoopProblem{T}; kwargs...) where {T <: Real}
    diagrams = (P13μ, P22μ)

    # Compute prefactors for both diagrams
    pref1 = diagram_prefactor(diagrams[1], prob.model, prob.k, prob.ps)
    pref2 = diagram_prefactor(diagrams[2], prob.model, prob.k, prob.ps)

    # Combined integrand evaluates both diagrams
    integrand = if prob.settings.batchmode
        @inline Base.@propagate_inbounds function (res, qμ, _)
            # qμ: 2 × N array with [log10(q); μ] across columns
            @inbounds for i in axes(qμ, 2)
                logq = qμ[1, i]
                μ = qμ[2, i]

                # Evaluate both kernels and combine
                kern1 = evaluate_kernel(diagrams[1], prob.model, logq, μ, prob.k, prob.ps)
                kern2 = evaluate_kernel(diagrams[2], prob.model, logq, μ, prob.k, prob.ps)

                res[1, i] = pref1 * kern1 + pref2 * kern2
            end
            return nothing
        end
    else
        @inline function (qμ, _)
            logq = qμ[1]
            μ = qμ[2]

            # Evaluate both kernels and combine
            kern1 = evaluate_kernel(diagrams[1], prob.model, logq, μ, prob.k, prob.ps)
            kern2 = evaluate_kernel(diagrams[2], prob.model, logq, μ, prob.k, prob.ps)

            return pref1 * kern1 + pref2 * kern2
        end
    end

    return _perform_integration(integrand, prob; kwargs...)
end

"""
    _solve_single(prob)

Compute single diagram contribution (P13μ or P22μ).

# Arguments
- `prob::OneLoopProblem`: Problem with specific diagram type

# Returns
Diagram contribution P_diagram(k).
"""
function _solve_single(prob::OneLoopProblem{T}; kwargs...) where {T <: Real}
    prefactor = diagram_prefactor(prob.diagram, prob.model, prob.k, prob.ps)

    # Single diagram integrand
    integrand = if prob.settings.batchmode
        @inline Base.@propagate_inbounds function (res, qμ, _)
            # qμ: 2 × N array with [log10(q); μ] across columns
            @inbounds for i in axes(qμ, 2)
                logq = qμ[1, i]
                μ = qμ[2, i]

                kern = evaluate_kernel(prob.diagram, prob.model, logq, μ, prob.k, prob.ps)
                res[1, i] = kern
            end
            return nothing
        end
    else
        @inline function (qμ, _)
            logq = qμ[1]
            μ = qμ[2]

            return evaluate_kernel(prob.diagram, prob.model, logq, μ, prob.k, prob.ps)
        end
    end

    return _perform_integration(integrand, prob; prefactor = prefactor, kwargs...)
end

"""
    _perform_integration(integrand!::F, prob::OneLoopProblem{T}) where {F,T<:Real}

Execute numerical integration over loop momentum and angle.

Sums contributions from multiple domains if `split_domains=true`.

# Arguments
- `integrand!`: In-place integrand function
- `prob::OneLoopProblem`: Problem with integration settings

# Returns
Integrated result.
"""
function _perform_integration(integrand::F, prob::OneLoopProblem{T}; prefactor = one(T), reltol = T(DEFAULT_ϵ_REL), abstol = T(DEFAULT_ϵ_ABS), maxiters = 500_000, kwargs...) where {F, T <: Real}
    # Figure out the return type of the integrand


    integration_function = if prob.settings.batchmode
        prototype = zeros(T, 1, 1)
        BatchIntegralFunction(integrand, prototype)
    else
        IntegralFunction(integrand)
    end

    # Get integration domains
    domains = integration_domains(prob.k, true, prob.settings)

    # Sum contributions from all domains, collecting success of each
    retcode = Ref(SciMLBase.ReturnCode.Success)
    value = mapreduce(+, domains; init = zero(T)) do domain
        int_prob = IntegralProblem(integration_function, domain)
        sol = solve(
            int_prob, prob.settings.integrator; reltol = reltol, abstol = abstol, maxiters = maxiters, kwargs...
        )
        if !SciMLBase.successful_retcode(sol.retcode)
            @warn "Integration did not converge" k = prob.k retcode = sol.retcode diagram = prob.diagram model = prob.model
            retcode[] = sol.retcode
        end
        prefactor * only(sol.u)
    end
    return retcode[], value
end

"""
    solve(prob::OneLoopBatchProblem; kwargs...)

Solve one-loop SPT for multiple k-modes, power spectra, and models.

Parallelizes over all `(ps, model, k, diagram)` combinations using multithreading.

# Arguments
- `prob::OneLoopBatchProblem`: Batch problem specification

# Returns
`OneLoopSolution` with solution array of shape `[ps_func, model]` holding
`CubicSpline` interpolations over k.

# Notes
- Uses `Threads.@threads` for parallelization across all task combinations
- Diagrams are summed after integration
- Integrator recommendations for diagram splitting:
  - `CubatureJLh`: split diagrams separately (default)
  - `CubaSUAVE`: combined diagrams
  - `CubaVEGAS`: combined diagrams
"""
function CommonSolve.solve(prob::OneLoopBatchProblem{T}; kwargs...) where {T}

    # Pre-allocate result array: [ps_function, model, k, diagram]
    result_per_diag = zeros(
        T,
        length(prob.pss),
        length(prob.models),
        length(prob.ks),
        length(prob.diagrams),
    )

    retcodes = fill(
        SciMLBase.ReturnCode.Success,
        length(prob.pss),
        length(prob.models),
        length(prob.ks),
        length(prob.diagrams),
    )

    # Generate all task combinations for parallelization
    n_ps = length(prob.pss)
    n_mod = length(prob.models)
    n_k = length(prob.ks)
    n_diag = length(prob.diagrams)

    tasks = CartesianIndices((n_ps, n_mod, n_k, n_diag))

    @debug "Starting threaded one-loop PS calculation over $(length(tasks)) tasks with $(Threads.nthreads()) threads"

    # Parallel loop over all combinations
    Threads.@threads for idx in tasks
        i_ps, i_mod, i_k, i_diag = Tuple(idx)

        ps = prob.pss[i_ps]
        model = prob.models[i_mod]
        k = prob.ks[i_k]
        diag = prob.diagrams[i_diag]

        single_prob = OneLoopProblem(k, model, ps; diagram = diag, settings = prob.settings)
        # Compute one-loop PS for this combination and diagram
        retcodes[i_ps, i_mod, i_k, i_diag], result_per_diag[i_ps, i_mod, i_k, i_diag] = solve(single_prob; kwargs...)
    end

    # Overall retcode: Success only if every task converged
    retcode = all(SciMLBase.successful_retcode, retcodes) ?
        SciMLBase.ReturnCode.Success : SciMLBase.ReturnCode.Failure

    # Sum over diagram dimension
    result = dropdims(sum(result_per_diag; dims = 4); dims = 4) # [ps_function, model, k]

    # Mask outliers where the integrator has missed the k=q singularity in the P22 integral mostly
    mask = [hampel_filter_mask(result[i_ps, i_mod, :]; window = 3, threshold = 2.0) for i_ps in 1:n_ps, i_mod in 1:n_mod]
    total_bad = sum(sum(.~mask[i_ps, i_mod]) for i_ps in 1:n_ps for i_mod in 1:n_mod)
    @debug "$total_bad failed integrations"
    total_bad / n_k > 0.1 && @warn "[DarkCosmo.OneLoopSPT] $total_bad ($(round(total_bad / n_k * 100; sigdigits = 3))%) failed integrations; consider tightening the tolerances/increase the grid points."

    # Create interpolations over k for each (ps_func, model) combination
    itps = [
        CubicSpline(
                @view(result[i_ps, i_mod, mask[i_ps, i_mod]]),
                @view(prob.ks[mask[i_ps, i_mod]]);
                extrapolation = ExtrapolationType.Extension
            ) for i_ps in 1:n_ps, i_mod in 1:n_mod
    ]

    return OneLoopSolution(retcode, prob, itps)
end
