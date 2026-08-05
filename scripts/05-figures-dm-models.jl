# %% Setup
include("00-setup.jl")

# %% Load data
@load joinpath(resultdir, "03-delta-profile.jld2") results αgrid thresholds

# %% Plot exclusion curve
let
    ks_plot = [1 / r.α for r in results]
    δ_CL95 = [r.CL95 for r in results]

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

    # Truth
    hlines!(ax, 1.0; linestyle = :dot, color = Makie.wong_colors()[1], linewidth = 2, label = L"\delta = 1\ \text{(truth)}")

    # 95% CL band (fill from lower limit up to truth)
    band!(
        ax, ks_plot, zeros(length(ks_plot)), δ_CL95;
        color = (Makie.wong_colors()[6], 0.25), label = L"95\%\ \mathrm{CL\ excluded}"
    )

    # Limit curves
    lines!(ax, ks_plot, δ_CL95; color = Makie.wong_colors()[6], linewidth = 1.5)

    # Mark any failed (NaN) points (if everything is correct there should be none, but lets keep this here)
    nan_mask = isnan.(δ_CL95) #.| isnan.(δ_σ1)
    any(nan_mask) && scatter!(
        ax, ks_plot[nan_mask], fill(0.0, sum(nan_mask));
        marker = :xcross, color = :red, markersize = 8, label = "no crossing found"
    )

    # Mark the data region
    #    vspan!(ax, (1 ./ extrema(data_λcdm.qs .* velocity_conversion'))..., color = (:maroon, 0.1), label = "data region")
    #    vlines!(ax, 1 / k1dfilter, color = :maroon, label = L"k_\mathrm{filter}")

    axislegend(ax; position = :lb)

    save(joinpath(resultdir, "03-delta-profile.pdf"), f; backend = CairoMakie, pt_per_unit = 1)
    f
end
