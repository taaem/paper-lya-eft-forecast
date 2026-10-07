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

# %% Load compressed FIM
@info "Loading compressed FIM..."
FIM = jldopen(joinpath(resultdir, "FIM-Δ2starnstar-gaussian=$(gaussian_analysis).jld2"))["FIM"]
params_nt = (; δΔ2star = 0.0, δnstar = 0.0, nuissance = nuissance_nt, bias = bias_nt)
θ = ComponentArray(params_nt)
scenarios = (; conservative = :conservative, moderate = :moderate, aggressive = :aggressive)
cov = NamedTuple(
    [
        scenario => ComponentMatrix(
                Symmetric(inv(FIM + prior_to_fisher!(zero(FIM), prior_from_scenario(scenario, θ)))),
                ComponentArrays.getaxes(FIM)
            )[(:δΔ2star, :δnstar), (:δΔ2star, :δnstar)]
            for scenario in keys(scenarios)
    ]
)
@info "Compressed FIM loaded and marginalized"

# %%
i_m = 2
β = βs[2]
γ = γs[2]
@info "Using β = $(round(β; sigdigits = 2)), γ = $(round(γ; sigdigits = 2))"

# %% Define functions
Δ2star_ref, nstar_ref, αstar_ref = LyαTopEFT.extract_compressed_parameters(pslin, zs, D₊s, velocity_conversion)
dists = NamedTuple(
    [
        scenario => MvNormal([Δ2star_ref, nstar_ref], cov[scenario])
            for scenario in keys(scenarios)
    ]
)

function profile_loglik(
        α, δ, dist
    )
    # Create the modified linear power spectrum
    pslin_mod = CosmoCore.LogSpline(LyαTopEFT.pslin_αβγδ.(Ref(pslin), kslin, α, β, γ, δ), kslin; extrapolation = ExtrapolationType.Extension)
    # Extract the compressed parameters from the modified power spectrum
    Δ2star, nstar, αstar = LyαTopEFT.extract_compressed_parameters(pslin_mod, zs, D₊s, velocity_conversion)
    # Compute the log-likelihood of the compressed parameters under the given distribution
    return loglikelihood(dist, [Δ2star, nstar])
end

"""
    find_δ_lim(α, thr, mle_truth; δ_init = 1.0, δstep = 0.05, max_failed_optim = 2)

Find the limit of δ for a given α by bisecting the log-likelihood and interpolating.
"""
function find_δ_lim(
        α, thr, lp_truth, dist; δ_init = 1.0, δstep = 0.05
    )
    # Initialize the search for the limit of δ
    δ_prev, ΔL_prev = δ_init, 0.0

    while δ_prev > 0.0
        # Compute the next δ value and the log-likelihood at that point and use the previous params as a starting point
        δ_next = max(δ_prev - δstep, 0.0)
        lp_next = profile_loglik(α, δ_next, dist)

        # Extract the return code and log-likelihood of the next step
        ΔL_next = -2 * (lp_next - lp_truth)

        # We have found a point where ΔL exceeds the threshold, so refine the bracket and interpolate
        if ΔL_next > thr
            # refine the bracket with one bisection step before interpolating
            δ_mid = (δ_prev + δ_next) / 2
            ΔL_mid = -2 * (profile_loglik(α, δ_mid, dist)[1] - lp_truth)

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

        δ_prev, ΔL_prev = δ_next, ΔL_next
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

results = map(scenarios) do scenario
    @info "Computing $(scenario)"
    distribution = dists[scenario]

    # The true MLE for δ = 1.0 (no suppression) and any α (let's take the middle point)
    lp_truth = profile_loglik(αgrid[1], 1.0, distribution)
    @info "True $(scenario): $(lp_truth) ()"

    # %% Compute the exclusion curve for α, δ
    @info "Computing exclusion curve"
    tresults = map(αgrid) do α
        δ_lim = map(thresholds) do thr
            find_δ_lim(α, thr, lp_truth, distribution)
        end
        (; α, δ_lim...)
    end
    @info "Exclusion curve computed"
    @info "Done with $(scenario)"
    tresults
end

# Load the EFT results
i_m = 2
eft_results = jldopen(joinpath(resultdir, "03-delta-profile-gaussian=$(gaussian_analysis).jld2"))["results"][i_m]

# %% Plot (same as before)
let
    ks_plot = reverse([1 / r.α for r in first(results)])
    ks_plot_smooth = logrange(ks_plot[1], ks_plot[end], length = 1000)

    f = Figure(size = (440, 280); fontsize = 11)
    ax = Makie.Axis(
        f[1, 1];
        xscale = log10,
        xlabel = L"k_\mathrm{cut} \quad \left[h\;\mathrm{Mpc}^{-1}\right]",
        ylabel = L"1 - \delta",
        # yticks = 0.0:0.1:1.0,
        yticks = LogTicks(-2:1),
        yminorticksvisible = true, yminorgridvisible = true,
        yminorticks = IntervalsBetween(9),
        yscale = log10,
        xticks = LogTicks(-1:2),
        xminorticksvisible = true, xminorgridvisible = true,
        xminorticks = IntervalsBetween(9),
        limits = ((1.0e-1, 1.0e2), (1.0e-2, 1.0)),
    )

    # Add secondary axis for the corresponding α
    axtop = Makie.Axis(
        f[1, 1];
        xaxisposition = :top,
        xscale = log10,
        xlabel = L"\alpha \quad \left[\mathrm{Mpc}\;h^{-1}\right]",
        xticks = reverse([1.0e-2, 1.0e-1, 1.0e0, 1.0e1]),
    )
    hidespines!(axtop)
    hideydecorations!(axtop)
    xlims!(axtop, 1.0e1, 1.0e-2)

    # Mark the data region
    data_spans = [extrema(data_mock.qs[i] * velocity_conversion[i]) for i in eachindex(zs)]
    p_data = vspan!(
        ax, data_spans .|> first |> minimum |> inv, data_spans .|> last |> maximum |> inv;
        color = Makie.ColorSchemes.batlowS[2], alpha = 0.5
    )

    p_star = vlines!(ax, 0.009 * velocity_conversion[zs .≈ 3.0], color = :gray, linewidth = 2, linestyle = :dot)

    excl_eft = let scenario = :moderate, r = eft_results[:moderate]
        δ_CL95 = [i.CL95 for i in r]

        # Smooth interpolation of the limit, no overshooting
        δ_CL95_smooth = PCHIPInterpolation(δ_CL95, ks_plot)
        δ_CL95_smooth_values = δ_CL95_smooth.(ks_plot_smooth)

        color = Cycled(5)
        p_band = band!(
            ax, reverse(ks_plot_smooth), ones(length(ks_plot_smooth)), 1 .- δ_CL95_smooth_values;
            color = color, alpha = 0.5
        )

        # Limit curves
        line = lines!(ax, reverse(ks_plot_smooth), 1 .- δ_CL95_smooth_values; color = color, linestyle = :solid, linewidth = 1.5)
        band_line = LineElement(;
            linestyle = :solid, color = color,
            points = Point2f[(0, 1.0), (1, 1.0)]   # near the top of the swatch instead of centered
        )

        [p_band, band_line]
    end

    excl_comp = let scenario = :moderate, r = results[:moderate]
        color = Cycled(1)
        δ_CL95 = [i.CL95 for i in r]

        # Smooth interpolation of the limit, no overshooting
        δ_CL95_smooth = PCHIPInterpolation(δ_CL95, ks_plot)
        δ_CL95_smooth_values = δ_CL95_smooth.(ks_plot_smooth)

        # 95% CL band (fill from lower limit up to truth)
        p_band = band!(
            ax, reverse(ks_plot_smooth), ones(length(ks_plot_smooth)), 1 .- δ_CL95_smooth_values;
            color = color, alpha = 0.5
        )

        # Limit curves
        lines!(ax, reverse(ks_plot_smooth), 1 .- δ_CL95_smooth_values; linestyle = :solid, color = color, linewidth = 1.5)
        band_line = LineElement(;
            linestyle = :solid, color = color,
            points = Point2f[(0, 1.0), (1, 1.0)]   # near the top of the swatch instead of centered
        )

        # Mark any failed (NaN) points (if everything is correct there should be none, but lets keep this here)
        nan_mask = isnan.(δ_CL95) #.| isnan.(δ_σ1)
        any(nan_mask) && scatter!(
            ax, ks_plot[nan_mask], fill(0.0, sum(nan_mask));
            marker = :xcross, color = :black, markersize = 8, label = "no crossing found"
        )

        [p_band, band_line]
    end

    axislegend(
        ax, [PolyElement(color = :transparent)], [L"\beta \approx %$(round(β; sigdigits = 2)), \; \gamma \approx %$(round(γ; sigdigits = 2))"];
        position = :lt,
        patchsize = (0, 0),      # hide the symbol column
        patchlabelgap = 0,
    )

    axislegend(
        ax,
        [p_data, p_star, excl_eft, excl_comp],
        ["Data", L"k_\star|_{z=3}", "EFT (Moderate)", "Compressed (Moderate)"];
        position = :rb, nbanks = 2, orientation = :horizontal
    )

    save(joinpath(resultdir, "07-delta-profile-gaussian=$gaussian_analysis-compressed.pdf"), f; backend = CairoMakie, pt_per_unit = 1)
end
