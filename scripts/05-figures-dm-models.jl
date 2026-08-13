# %% Setup
include("00-setup.jl")

# %% Load data
@load joinpath(resultdir, "03-delta-profile-gaussian=$(gaussian_analysis).jld2") results αgrid thresholds
data_mock, _, _, _, _ = load_data(:MOCK, zs, datadir = datadir; k_cuts = (q_min, q_max))

# TODO: introduce the scenarios in this plot as well.
# %% Plot exclusion curve
let
    ks_plot = reverse([1 / r.α for r in results])
    δ_CL95 = [r.CL95 for r in results]

    # Smooth interpolation of the limit, no overshooting
    ks_plot_smooth = logrange(ks_plot[1], ks_plot[end], length = 1000)
    δ_CL95_smooth = PCHIPInterpolation(δ_CL95, ks_plot)
    δ_CL95_smooth_values = δ_CL95_smooth.(ks_plot_smooth)

    f = Figure(size = (440, 280); fontsize = 11)
    ax = Makie.Axis(
        f[1, 1];
        xscale = log10,
        xlabel = L"k_\mathrm{cut} \quad \left[h\;\mathrm{Mpc}^{-1}\right]",
        ylabel = L"\delta",
        yticks = 0.0:0.1:1.0,
        xticks = [1.0e-1, 1.0e0, 1.0e1, 1.0e2],
        xminorticksvisible = true, xminorgridvisible = true,
        xminorticks = IntervalsBetween(9),
        limits = ((1.0e-1, 1.0e2), (0.0, 1.05)),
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
    p_data, _ = [vlines!(ax, extremum, color = Cycled(6), linestyle = :dash, label = L"data limits") for extremum in 1 ./ extrema(data_mock.qs .* velocity_conversion')]
    # vlines!(ax, last(1 ./ extrema(data_mock.qs .* velocity_conversion')), color = Cycled(6), linestyle = :dash)

    # Truth
    p_truth = hlines!(ax, 1.0; linestyle = :dot, color = Cycled(1), linewidth = 2, label = L"\delta = 1\ \text{(truth)}")

    # 95% CL band (fill from lower limit up to truth)
    p_band = band!(
        ax, reverse(ks_plot_smooth), zeros(length(ks_plot_smooth)), δ_CL95_smooth_values;
        color = Cycled(2), alpha = 0.3, label = L"95\%\ \mathrm{CL\ excluded}"
    )

    # Limit curves
    lines!(ax, reverse(ks_plot_smooth), δ_CL95_smooth_values; color = Cycled(2), linewidth = 1.5)
    band_line = LineElement(
        color = Cycled(2), linewidth = 1.5,
        points = Point2f[(0, 1.0), (1, 1.0)]   # near the top of the swatch instead of centered
    )

    # Mark any failed (NaN) points (if everything is correct there should be none, but lets keep this here)
    nan_mask = isnan.(δ_CL95) #.| isnan.(δ_σ1)
    any(nan_mask) && scatter!(
        ax, ks_plot[nan_mask], fill(0.0, sum(nan_mask));
        marker = :xcross, color = :black, markersize = 8, label = "no crossing found"
    )

    axislegend(
        ax,
        [[p_band, band_line], p_truth, p_data],
        [L"95\%\ \mathrm{CL\ excluded}", L"\delta = 1\ \text{(truth)}", "data limits"];
        position = :lb, rowgap = 0
    )

    save(joinpath(resultdir, "05-delta-profile-gaussian=$gaussian_analysis.pdf"), f; backend = CairoMakie, pt_per_unit = 1)
end
