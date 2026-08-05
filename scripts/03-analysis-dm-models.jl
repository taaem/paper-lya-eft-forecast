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


HCD_KEYS = [:f_HCD_LLS, :f_HCD_subDLA, :f_HCD_smallDLA, :f_HCD_largeDLA]
"""
Profile the log-likelihood for a given value of `α` and `δ`.
"""
function profile_loglik(
        α, δ; initial_params = (;
            bias = bias_nt,
            nuissance = merge(metals_nt, hcd_nt),
        )
    )
    # Create the modified linear power spectrum
    pslin_mod = LogSpline(LyαTopEFT.pslin_αβγδ.(Ref(pslin), kslin, α, β, γ, δ), kslin; extrapolation = ExtrapolationType.Extension)
    # Compute the projected 1D power spectrum at 1-loop order
    ps1d = LyαTopEFT.solve_oneloop_and_project(pslin_mod, D₊s, velocity_conversion, zs)

    # Commented out variables are optimized while the rest is fixed
    m = fix(
        LyαTopEFT.model_1d(ps1d, data_mock; F_bar), (;
            nuissance = (;
                # f_HCD_LLS = params_hcd_λcdm.f_HCD_LLS,
                # f_HCD_subDLA = params_hcd_λcdm.f_HCD_subDLA,
                # f_HCD_smallDLA = params_hcd_λcdm.f_HCD_smallDLA,
                # f_HCD_largeDLA = params_hcd_λcdm.f_HCD_largeDLA,
                f_SiIII = metals_nt.f_SiIII,
                k_SiIII = metals_nt.k_SiIII,
                f_SiII = metals_nt.f_SiII,
                k_SiII = metals_nt.k_SiII,
                # f_SiII_SiII = params_metals_λcdm.f_SiII_SiII,
                # k_SiII_SiII = params_metals_λcdm.k_SiII_SiII,
                r_SiIIa = metals_nt.r_SiIIa,
                r_SiII_SiIII = metals_nt.r_SiII_SiIII,
            ),
        )
    )

    # mle_nm = maximum_likelihood(
    #     m, NelderMead();
    #     initial_params = InitFromParams(initial_params),
    #     maxiters = 10_000
    # )

    # # Clean up any non-finite estimates safely by rebuilding the NamedTuples
    # params_nm = sanitize_params(mle_nm.params, initial_params)

    mle_lbfgs = maximum_likelihood(
        m, LBFGS();
        initial_params = InitFromParams(initial_params),
        maxiters = 10_000
    )

    # Not a real failure if HCDs are failed to be detected
    if !SciMLBase.successful_retcode(mle_lbfgs.optim_result.retcode)
        params_lbfgs = sanitize_params(mle_lbfgs.params, initial_params)
        fixed_hcd = Dict{Symbol, Float64}()
        nuis_estimates = NamedTuple(mle_lbfgs.params[@varname(nuissance)])

        for key in HCD_KEYS
            val = get(nuis_estimates, key, NaN)
            if isfinite(val) && isapprox(val, 1.0e-11; atol = 1.0e-11)
                @warn "HCD parameter $key is close to zero: $(round(val; sigdigits = 2)) 1.0e-11"
                fixed_hcd[key] = 1.0e-11
            end
        end

        if isempty(fixed_hcd)
            return mle_lbfgs, false
        end

        # Refit with fixed HCD parameters
        mle = maximum_likelihood(
            fix(m, (; nuissance = NamedTuple(fixed_hcd))), LBFGS();
            initial_params = InitFromParams(params_lbfgs),
            maxiters = 10_000
        )
        return mle_lbfgs, mle.optim_result.retcode
    end

    return mle_lbfgs, mle_lbfgs.optim_result.retcode
end

"""
    find_δ_lim(α, thr, mle_truth; δ_init = 1.0, δstep = 0.05, max_failed_optim = 2)

Find the limit of δ for a given α by bisecting the log-likelihood and interpolating.
"""
function find_δ_lim(α, thr, mle_truth; δ_init = 1.0, δstep = 0.05, max_failed_optim = 2)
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
        lp_next, retcode = profile_loglik(α, δ_next)
        # Bail if too many failures in a row
        if !SciMLBase.successful_retcode(retcode)
            failed_optim += 1
            if failed_optim == max_failed_optim
                return NaN
            end
        else
            failed_optim = 0
        end
        # Extract the return code and log-likelihood of the next step
        next_retcode = lp_next.optim_result.retcode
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
            ΔL_mid = -2 * (profile_loglik(α, δ_mid)[1].lp - mle_truth.lp)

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
# The true MLE for δ = 1.0 (no suppression) and any α (let's take the middle point)
mle_truth, _ = profile_loglik(αgrid[10], 1.0)
@info "True MLE: $(mle_truth.lp) ($(mle_truth.optim_result.retcode))"

# %% Compute the exclusion curve for α, δ
@info "Computing exclusion curve"
results = tmap(αgrid) do α
    δ_lim = map(thresholds) do thr
        find_δ_lim(α, thr, mle_truth)
    end
    (; α, δ_lim...)
end
@info "Exclusion curve computed"

# %% Save results
jldsave(joinpath(resultdir, "03-delta-profile.jld2"); results, αgrid, thresholds)
@info "Results saved"
