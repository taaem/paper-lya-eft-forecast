# %% Setup
@info "Running DM model analysis from compressed parameters..."
include("00-setup.jl")

# %% Load mock data with appropriate data cuts
@info "Loading mock data..."
data_mock, fluxinput = load_data(:MOCK, zs, datadir = datadir; k_cuts = (q_min, q_max))

# %% Load compressed Fisher matrix
@info "Loading compressed Fisher matrix from $(joinpath(resultdir, "04-fisher-compressed.jld2"))..."
F = jldopen(joinpath(resultdir, "04-fisher-compressed.jld2"))["F"]
params_nt = merge((; δΔ2star = 0.0, δnstar = 0.0), generate_model_params(fluxinput))
θ = ComponentArray(params_nt)
scenarios = (; conservative = :conservative, moderate = :moderate, aggressive = :aggressive)
cov = NamedTuple(
    [
        scenario => ComponentMatrix(
                Symmetric(inv(F + prior_to_fisher!(zero(F), prior_from_scenario(scenario, θ)))),
                ComponentArrays.getaxes(F)
            )[(:δΔ2star, :δnstar), (:δΔ2star, :δnstar)]
            for scenario in keys(scenarios)
    ]
)

# %%
i_m = 2
β = βs[2]
γ = γs[2]

# %% Define functions
Δ2star_ref, nstar_ref, αstar_ref = extract_compressed_parameters(pslin, zs, D₊s, velocity_conversion)
dist_desi = MvNormal([Δ2star_ref, nstar_ref], get_DESI_compressed_covariance())
dists = NamedTuple([scenario => MvNormal([Δ2star_ref, nstar_ref], cov[scenario]) for scenario in keys(scenarios)])

αgrid = logrange(0.02, 10.0, 20)
δrange = (1.0, 0.01)
parametergrid = [(α, δ = δrange) for α in αgrid]
# The thresholds for exclusion
# 95% CL one sided -> 90% CL two sided (https://people.richland.edu/james/lecture/m170/tbl-chi.html)
threshold = χ²threshold(0.95; sides = 1)
scenarios = (; conservative = :conservative, moderate = :moderate, aggressive = :aggressive)

@info "Running parameter scan for β = $(β), γ = $(γ), scenarios = $(keys(scenarios))..."

results = map(scenarios) do scenario
    @info "Computing $(scenario)..."
    distribution = dists[scenario]

    model = model_lin𝐏_αβγδ_compressed(pslin, distribution.μ, distribution.Σ, zs, D₊s, velocity_conversion) | (; β, γ)

    scan = LineScan(parametergrid, (lp, lp_ref) -> LoopsInTheForest.score_sqrtΔχ²(lp, lp_ref; offset = threshold), A42())

    scan(nothing, model; find_zero_args = (; xatol = 0.01), estimator = MLE())
end

results_desi = let
    @info "Computing DESI scenario..."

    model = model_lin𝐏_αβγδ_compressed(pslin, dist_desi.μ, dist_desi.Σ, zs, D₊s, velocity_conversion) | (; β, γ)

    scan = LineScan(parametergrid, (lp, lp_ref) -> LoopsInTheForest.score_sqrtΔχ²(lp, lp_ref; offset = threshold), A42())

    scan(nothing, model; find_zero_args = (; xatol = 0.01))
end


# Load the EFT results
@info "Loading EFT results from $(joinpath(resultdir, "03-delta-profile.jld2"))..."
i_m = 2
eft_results = jldopen(joinpath(resultdir, "03-delta-profile.jld2"))["results"][i_m]

# %% Plot (same as before)
@info "Plotting results..."
let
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
        ax, data_spans .|> first |> minimum, data_spans .|> last |> maximum;
        color = Makie.ColorSchemes.batlowS[2], alpha = 0.5
    )

    p_star = vlines!(ax, 0.009 * velocity_conversion[zs .≈ 3.0], color = :gray, linewidth = 2, linestyle = :dot)

    plot_eft = let scenario = :moderate, r = eft_results[:moderate]
        color = Cycled(5)

        αs, δs, _ = extract(r)
        ks = reverse(1 ./ αs)
        ks_fg = logrange(extrema(ks)..., length = 1000)
        # Smooth interpolation of the limit, no overshooting
        δs_itp = pchip_interp(ks, reverse(δs))

        # Fill band
        p_band = band!(ax, ks_fg, ones(length(ks_fg)), 1 .- δs_itp(ks_fg); color = color, alpha = 0.5)
        # Limit curves
        lines!(ax, ks_fg, 1 .- δs_itp(ks_fg); color = color, linestyle = :solid, linewidth = 1.5)
        # Construct Legend Element manually
        band_line = LineElement(; linestyle = :solid, color = color, points = Point2f[(0, 1.0), (1, 1.0)])

        [p_band, band_line]
    end

    plot_compressed = let r = results[:moderate]
        color = Cycled(1)
        αs, δs, _ = extract(r)
        ks = reverse(1 ./ αs)
        ks_fg = logrange(extrema(ks)..., length = 1000)
        # Smooth interpolation of the limit, no overshooting
        δs_itp = pchip_interp(ks, reverse(δs))


        # Fill band
        p_band = band!(ax, ks_fg, ones(length(ks_fg)), 1 .- δs_itp(ks_fg); color = color, alpha = 0.5)
        # Limit curves
        lines!(ax, ks_fg, 1 .- δs_itp(ks_fg); color = color, linestyle = :solid, linewidth = 1.5)
        # Construct Legend Element manually
        band_line = LineElement(; linestyle = :solid, color = color, points = Point2f[(0, 1.0), (1, 1.0)])

        [p_band, band_line]
    end

    # Dummy legend to show the β, γ values
    axislegend(
        ax, [PolyElement(color = :transparent)], [L"\beta \approx %$(round(β; sigdigits = 2)), \; \gamma \approx %$(round(γ; sigdigits = 2))"];
        position = :lt, patchsize = (0, 0), patchlabelgap = 0,
    )

    # Real legend for the curves
    Legend(
        f[1, 2],
        [[p_data, p_star], [plot_eft, plot_compressed]],
        [["Data", L"k_\star|_{z=3}"], ["EFT", "Compressed"]],
        [nothing, "Moderate"]; groupgap = 3,
    )

    save(joinpath(resultdir, "07-delta-profile-compressed-comparison.pdf"), f; backend = CairoMakie, pt_per_unit = 1)
end

# %% DESI covariance
let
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
        ax, data_spans .|> first |> minimum, data_spans .|> last |> maximum;
        color = Makie.ColorSchemes.batlowS[2], alpha = 0.5
    )

    p_star = vlines!(ax, 0.009 * velocity_conversion[zs .≈ 3.0], color = :gray, linewidth = 2, linestyle = :dot)

    plot_compressed = let r = results_desi
        color = Cycled(3)
        αs, δs, _ = extract(r)
        ks = reverse(1 ./ αs)
        ks_fg = logrange(extrema(ks)..., length = 1000)
        # Smooth interpolation of the limit, no overshooting
        δs_itp = pchip_interp(ks, reverse(δs))


        # Fill band
        p_band = band!(ax, ks_fg, ones(length(ks_fg)), 1 .- δs_itp(ks_fg); color = color, alpha = 0.5)
        # Limit curves
        lines!(ax, ks_fg, 1 .- δs_itp(ks_fg); color = color, linestyle = :solid, linewidth = 1.5)
        # Construct Legend Element manually
        band_line = LineElement(; linestyle = :solid, color = color, points = Point2f[(0, 1.0), (1, 1.0)])

        [p_band, band_line]
    end


    plot_eft = let scenario = :moderate, r = eft_results[:moderate]
        color = Cycled(5)

        αs, δs, _ = extract(r)
        ks = reverse(1 ./ αs)
        ks_fg = logrange(extrema(ks)..., length = 1000)
        # Smooth interpolation of the limit, no overshooting
        δs_itp = pchip_interp(ks, reverse(δs))


        # Fill band
        p_band = band!(ax, ks_fg, ones(length(ks_fg)), 1 .- δs_itp(ks_fg); color = color, alpha = 0.5)
        # Limit curves
        lines!(ax, ks_fg, 1 .- δs_itp(ks_fg); color = color, linestyle = :solid, linewidth = 1.5)
        # Construct Legend Element manually
        band_line = LineElement(; linestyle = :solid, color = color, points = Point2f[(0, 1.0), (1, 1.0)])

        [p_band, band_line]
    end


    axislegend(
        ax, [PolyElement(color = :transparent)], [L"\beta \approx %$(round(β; sigdigits = 2)), \; \gamma \approx %$(round(γ; sigdigits = 2))"];
        position = :lt,
        patchsize = (0, 0),
        patchlabelgap = 0,
    )

    axislegend(
        ax,
        [p_data, plot_eft, plot_compressed],
        ["Data", "EFT (Moderate)", L"Compressed ($\mathbf{C}_\mathrm{DESI}$)"];
        position = :rb
    )

    save(joinpath(resultdir, "07-delta-profile-desi-compressed.pdf"), f; backend = CairoMakie, pt_per_unit = 1)
    f
end
