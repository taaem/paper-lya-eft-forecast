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

# %% Define functions

is_all_finite(nt) = all(v -> v isa NamedTuple ? is_all_finite(v) : isfinite(v), nt)

function sanitize_params(mle_params, fallback)
    bias_cand = NamedTuple(mle_params[@varname(bias)])
    nuis_cand = NamedTuple(mle_params[@varname(nuissance)])

    clean_bias = NamedTuple(
        k => (haskey(bias_cand, k) && isfinite(bias_cand[k])) ? bias_cand[k] : fallback.bias[k]
            for k in keys(fallback.bias)
    )

    clean_nuis = NamedTuple(
        k => (haskey(nuis_cand, k) && isfinite(nuis_cand[k])) ? nuis_cand[k] : fallback.nuissance[k]
            for k in keys(fallback.nuissance)
    )

    return (; bias = clean_bias, nuissance = clean_nuis)
end


HCD_KEYS = [:log_f_HCD_LLS, :log_f_HCD_subDLA, :log_f_HCD_smallDLA, :log_f_HCD_largeDLA]
"""
Profile the log-likelihood for a given value of `α` and `δ`.
"""
function profile_loglik(
        α, δ;
        initial_params = (; bias = bias_nt, nuissance = nuissance_nt),
        prior = (; bias = LyαTopEFT.default_prior_bias(), nuissance = merge(LyαTopEFT.default_prior_metals(), LyαTopEFT.default_prior_hcd())),
    )
    # Create the modified linear power spectrum
    pslin_mod = LogSpline(LyαTopEFT.pslin_αβγδ.(Ref(pslin), kslin, α, β, γ, δ), kslin; extrapolation = ExtrapolationType.Extension)
    # Compute the projected 1D power spectrum at 1-loop order
    ps1d = LyαTopEFT.solve_oneloop_and_project(pslin_mod, D₊s, velocity_conversion, zs)

    # Commented out variables are optimized while the rest is fixed
    m = fix(
        LyαTopEFT.model_1d(ps1d, data_mock; F_bar, new_metal_model = false, prior), (;
            nuissance = (;
                # log_f_HCD_LLS = params_hcd_λcdm.log_f_HCD_LLS,
                # log_f_HCD_subDLA = params_hcd_λcdm.log_f_HCD_subDLA,
                # log_f_HCD_smallDLA = params_hcd_λcdm.log_f_HCD_smallDLA,
                # log_f_HCD_largeDLA = params_hcd_λcdm.log_f_HCD_largeDLA,
                log_f_SiIII = initial_params.nuissance.log_f_SiIII,
                log_k_SiIII = initial_params.nuissance.log_k_SiIII,
                log_f_SiII = initial_params.nuissance.log_f_SiII,
                log_k_SiII = initial_params.nuissance.log_k_SiII,
                # log_f_SiII_SiII = params_metals_λcdm.log_f_SiII_SiII,
                # log_k_SiII_SiII = params_metals_λcdm.log_k_SiII_SiII,
                log_r_SiIIa = initial_params.nuissance.log_r_SiIIa,
                log_r_SiII_SiIII = initial_params.nuissance.log_r_SiII_SiIII,
            ),
        )
    )

    # Not used pre-optimizer run
    # mle_nm = maximum_likelihood(
    #     m, NelderMead();
    #     initial_params = InitFromParams(initial_params),
    #     maxiters = 10_000
    # )
    # # Clean up any non-finite estimates safely by rebuilding the NamedTuples
    # params_nm = sanitize_params(mle_nm.params, initial_params)

    # Run the LBFGS optimizer to find the maximum a posteriori estimate
    mle_lbfgs = maximum_a_posteriori(
        m, LBFGS();
        initial_params = InitFromParams(initial_params),
        maxiters = 35_000
    )

    # Not a real failure if HCDs are failed to be detected, this logic is a bit tricky
    # but it accounts for numerical instability in the HCD parameter estimates
    if !SciMLBase.successful_retcode(mle_lbfgs.optim_result.retcode)
        params_lbfgs = sanitize_params(mle_lbfgs.params, initial_params)
        fixed_hcd = Dict{Symbol, Float64}()
        nuis_estimates = NamedTuple(mle_lbfgs.params[@varname(nuissance)])

        for key in HCD_KEYS
            val = get(nuis_estimates, key, NaN)
            if isfinite(val) && isapprox(val, -11.0; atol = 0.1)
                @warn "HCD parameter $key is close to zero: $(round(val; sigdigits = 2)) -11.0"
                fixed_hcd[key] = -11.0
            end
        end

        # The HCDs where not the problem
        if isempty(fixed_hcd)
            @warn "Failed to converge and HCDs are not the problem, returning failure..."
            return mle_lbfgs, SciMLBase.ReturnCode.Failure
        end

        # Refit with fixed HCD parameters
        mle = maximum_a_posteriori(
            fix(m, (; nuissance = NamedTuple(fixed_hcd))), LBFGS();
            initial_params = InitFromParams(params_lbfgs), # Should we start from the original estimate or the previous run?
            maxiters = 20_000
        )
        # The failure before was an artifact of the HCDs being undetectable, but with them fixed the fit works,
        # so let's trust the original result
        return mle_lbfgs, mle.optim_result.retcode
    end

    return mle_lbfgs, mle_lbfgs.optim_result.retcode
end

"""
    find_δ_lim(α, thr, mle_truth; δ_init = 1.0, δstep = 0.05, max_failed_optim = 2)

Find the limit of δ for a given α by bisecting the log-likelihood and interpolating.
"""
function find_δ_lim(
        α, thr, mle_truth; δ_init = 1.0, δstep = 0.05, max_failed_optim = 2,
        initial_params = (; bias = bias_nt, nuissance = nuissance_nt),
        prior = (; bias = LyαTopEFT.default_prior_bias(), nuissance = merge(LyαTopEFT.default_prior_metals(), LyαTopEFT.default_prior_hcd())),
    )
    # Initialize the search for the limit of δ
    δ_prev, ΔL_prev, params_prev = δ_init, 0.0, (;
            bias = NamedTuple(mle_truth.params[@varname(bias)]),
            nuissance = NamedTuple(mle_truth.params[@varname(nuissance)]),
        )
    # Counter for failed optimizations, we only want to count actual optimizer minima, so we have this as a fallback
    failed_optim = 0

    # Limit the search to δ > 0.1 to avoid numerical instability
    while δ_prev > 0.1
        # Compute the next δ value and the log-likelihood at that point and use the previous params as a starting point
        δ_next = max(δ_prev - δstep, 0.0)
        lp_next, retcode_next = profile_loglik(α, δ_next; initial_params, prior)
        # Bail if too many failures in a row
        if !SciMLBase.successful_retcode(retcode_next)
            failed_optim += 1
            if failed_optim == max_failed_optim
                return NaN
            end
        else
            failed_optim = 0
        end
        # Extract the return code and log-likelihood of the next step
        ΔL_next = -2 * (lp_next.lp - mle_truth.lp)

        # Extract parameters and ONLY update params_prev if the result is valid/finite
        candidate_params = (;
            bias = NamedTuple(lp_next.params[@varname(bias)]),
            nuissance = NamedTuple(lp_next.params[@varname(nuissance)]),
        )
        if is_all_finite(candidate_params)
            params_next = candidate_params
        else
            params_next = params_prev # Fallback to last known good state
        end

        # We have found a point where ΔL exceeds the threshold, so refine the bracket and interpolate
        if ΔL_next > thr
            # refine the bracket with one bisection step before interpolating
            δ_mid = (δ_prev + δ_next) / 2
            ΔL_mid = -2 * (profile_loglik(α, δ_mid; initial_params, prior)[1].lp - mle_truth.lp)

            # if the midpoint ΔL exceeds the threshold, we have found the upper bound; otherwise, we have found the lower bound
            if ΔL_mid > thr
                δ_hi, δ_lo, ΔL_hi, ΔL_lo = δ_prev, δ_mid, ΔL_prev, ΔL_mid
            else
                δ_hi, δ_lo, ΔL_hi, ΔL_lo = δ_mid, δ_next, ΔL_mid, ΔL_next
            end

            # linearly interpolate to find the exact limit of δ
            t = (thr - ΔL_hi) / (ΔL_lo - ΔL_hi)
            return δ_hi + t * (δ_lo - δ_hi)
        end

        δ_prev, ΔL_prev, params_prev = δ_next, ΔL_next, params_next
    end
    # not excluded even at δ=0
    return 0.0
end

# %% Setup the grid and thresholds
@info "Setting up grid and thresholds"
# The grid in α
αgrid = logrange(0.02, 10.0, 20)
# The thresholds for exclusion
# 95% CL one sided -> 90% CL two sided (https://people.richland.edu/james/lecture/m170/tbl-chi.html)
thresholds = (CL95 = 2.71,)
@info "Thresholds: $(thresholds)"

# Do all 3 scenarios
scenarios = [:conservative, :moderate, :aggressive]

results = map(scenarios) do scenario
    @info "Computing $(scenario)"
    prior = prior_from_scenario(scenario, (; bias = bias_nt, nuissance = nuissance_nt))

    # The true MLE for δ = 1.0 (no suppression) and any α (let's take the middle point)
    _mle_truth = maximum_a_posteriori(
        LyαTopEFT.model_1d(ps1d_raw, data_mock; F_bar, new_metal_model = false, prior = prior), LBFGS();
        initial_params = InitFromParams((; bias = bias_nt, nuissance = nuissance_nt)),
        maxiters = 10_000
    )
    _params_truth = (;
        bias = NamedTuple(_mle_truth.params[@varname(bias)]),
        nuissance = NamedTuple(_mle_truth.params[@varname(nuissance)]),
    )
    @info "True $(obj): $(_mle_truth.lp) ($(_mle_truth.optim_result.retcode))"

    # %% Compute the exclusion curve for α, δ
    @info "Computing exclusion curve"
    tresults = tmap(αgrid) do α
        δ_lim = map(thresholds) do thr
            find_δ_lim(α, thr, _mle_truth; initial_params = _params_truth, prior = prior)
        end
        (; α, δ_lim...)
    end
    @info "Exclusion curve computed"
    @info "Done with $(scenario)"
    tresults
end


# %% Save results
jldsave(joinpath(resultdir, "03-delta-profile-gaussian=$(gaussian_analysis).jld2"); results, αgrid, thresholds)
@info "Results saved"

exit()
###########################################################################################################################################################################################################
# %% A little test with real data
# function calculate_grid_integrals(pslin, D₊s, velocity_conversion, zs, data; npoints = 50, β = 2 * 1.2, γ = -5 / 1.2, kwargs...)
#     αrange = logrange(0.01, 10.0, npoints)
#     δrange = range(0.1, 1.0, npoints)

#     parametergrid = collect(Iterators.product(αrange, δrange))

#     ps1dgrid = Array{Vector{OneDimProjSolution}}(undef, size(parametergrid))
#     ks = logrange(minimum(pslin.t), maximum(pslin.t), 1000)

#     Threads.@threads for I in CartesianIndices(parametergrid)
#         α, δ = parametergrid[I]
#         pslin_mod = LogSpline(LyαTopEFT.pslin_αβγδ.(Ref(pslin), ks, α, β, γ, δ), ks; extrapolation = ExtrapolationType.Extension)
#         ps1dgrid[I] = LyαTopEFT.solve_oneloop_and_project(pslin_mod, D₊s, velocity_conversion, zs; kwargs...)
#     end

#     return parametergrid, ps1dgrid
# end

# function calculate_grid_1d(ps1d, data, parametergrid; initial_params = (;), kwargs...)
#     Lgrid = Array{Turing.Optimisation.ModeResult}(undef, size(parametergrid))

#     Threads.@threads for I in CartesianIndices(parametergrid)
#         model = fix(
#             LyαTopEFT.model_1d(ps1d[I], data; F_bar, new_metal_model = false), (;
#                 nuissance = (;
#                     # f_HCD_LLS = params_hcd_λcdm.f_HCD_LLS,
#                     # f_HCD_subDLA = params_hcd_λcdm.f_HCD_subDLA,
#                     # f_HCD_smallDLA = params_hcd_λcdm.f_HCD_smallDLA,
#                     # f_HCD_largeDLA = params_hcd_λcdm.f_HCD_largeDLA,
#                     f_SiIII = initial_params.nuissance.f_SiIII,
#                     k_SiIII = initial_params.nuissance.k_SiIII,
#                     f_SiII = initial_params.nuissance.f_SiII,
#                     k_SiII = initial_params.nuissance.k_SiII,
#                     # f_SiII_SiII = params_metals_λcdm.f_SiII_SiII,
#                     # k_SiII_SiII = params_metals_λcdm.k_SiII_SiII,
#                     r_SiIIa = initial_params.nuissance.r_SiIIa,
#                     r_SiII_SiIII = initial_params.nuissance.r_SiII_SiIII,
#                 ),
#             )
#         )
#         Lgrid[I] = maximum_likelihood(model, LBFGS(); initial_params = InitFromParams(initial_params), link = true, maxiters = 10_000)
#     end

#     Lmax = maximum(getproperty.(Lgrid, :lp))
#     ΔL = -2 .* (getproperty.(Lgrid, :lp) .- Lmax)
#     χ²max = round(-2 * (Lmax + 0.5 * ((logdet(data.Σ) + length(data.P_vec) * log(2π)))); sigdigits = 4)

#     return parametergrid, Lgrid, ΔL, χ²max
# end
# parametergrid, ps1dgrid = calculate_grid_integrals(pslin, D₊s, velocity_conversion, zs, data_mock; npoints = 10, β, γ)
# parametergrid, Lgrid, ΔL, χ²max = calculate_grid_1d(
#     ps1dgrid, data_mock, parametergrid; initial_params = params_truth
# )
# @info "Done"
# results_test = tmap(αgrid) do α
#     # coarse scan — cache full ModeResults, don't call profile_loglik twice
#     coarse_δs = 0.1:0.05:1.0
#     coarse_mles = [profile_loglik(α, δ; initial_params = params_truth) for δ in coarse_δs]

#     # argmax over the cached results
#     _, idx_best = findmax(mle -> mle[1].lp, coarse_mles)
#     δ_best = coarse_δs[idx_best]
#     mle_best = coarse_mles[idx_best][1]

#     # δ=1 result from the coarse scan (last point) for detection significance
#     mle_δ1 = coarse_mles[end][1]

#     # detection significance: how many σ is δ=1 disfavoured vs δ̂?
#     # standard Wilks (interior point), one-sided
#     Δχ²_detection = -2 * (mle_δ1.lp - mle_best.lp)  # ≥ 0
#     Z_detection = sqrt(max(Δχ²_detection, 0.0))       # guard against tiny negative from numerical noise

#     # lower limit on δ: profile downward from δ̂
#     δ_lim = map(thresholds) do thr
#         find_δ_lim(α, thr, mle_best; δ_init = δ_best)
#     end

#     (; α, δ_best, Z_detection, δ_lim...)
# end
