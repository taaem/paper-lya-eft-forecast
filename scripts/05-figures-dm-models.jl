# %% Setup
include("00-setup.jl")

# %% Load data
@load joinpath(resultdir, "03-delta-profile-gaussian=$(gaussian_analysis).jld2") results αgrid thresholds
data_mock, _, _, _, _ = load_data(:MOCK, zs, datadir = datadir; k_cuts = (q_min, q_max));
results

# %% Plot exclusion curve
let
    ks_plot = reverse([1 / r.α for r in first(first(results))])
    ks_plot_smooth = logrange(ks_plot[1], ks_plot[end], length = 1000)

    f = Figure(size = (440, 600); fontsize = 11)
    p_data = nothing
    excl_el = nothing
    for i in eachindex(results)
        res = results[i]
        β = βs[i]
        γ = γs[i]

        ax = Makie.Axis(
            f[i, 1];
            xscale = log10,
            yscale = log10,
            xlabel = L"k_\mathrm{cut} \quad \left[h\;\mathrm{Mpc}^{-1}\right]",
            ylabel = L"1 - \delta",
            yticks = LogTicks(-2:0),
            xticks = LogTicks(-1:2),
            xminorticksvisible = true, xminorgridvisible = true,
            xminorticks = IntervalsBetween(9),
            yminorticksvisible = true, yminorgridvisible = true,
            yminorticks = IntervalsBetween(9),
            limits = ((1.0e-1, 4.0e1), (1.0e-2, 1.0)),
        )
        # Add secondary axis for the corresponding α
        if i == 1
            axtop = Makie.Axis(
                f[i, 1];
                xaxisposition = :top,
                xscale = log10,
                xlabel = L"\alpha \quad \left[\mathrm{Mpc}\;h^{-1}\right]",
                xticks = reverse([1.0e-2, 1.0e-1, 1.0e0, 1.0e1]),
                xgridvisible = false
            )
            hidespines!(axtop)
            hideydecorations!(axtop)
            xlims!(axtop, 1.0e1, 1 / 40)
        end

        # Mark the data region
        # p_data, _ = [vlines!(ax, extremum, color = Cycled(6), linestyle = :dash, label = L"data limits") for extremum in 1 ./ extrema(data_mock.qs .* velocity_conversion')]
        # vlines!(ax, last(1 ./ extrema(data_mock.qs .* velocity_conversion')), color = Cycled(6), linestyle = :dash)
        data_spans = [extrema(data_mock.qs[i] * velocity_conversion[i]) for i in eachindex(zs)]
        p_data = vspan!(
            ax, data_spans .|> first |> minimum |> inv, data_spans .|> last |> maximum |> inv;
            color = Makie.ColorSchemes.batlowS[2], alpha = 0.5
        )

        # Truth
        # p_truth = hlines!(ax, 1.0; linestyle = :dot, color = :black, linewidth = 2, label = L"\delta = 1\ \text{(truth)}")

        excl_el = map(collect(Iterators.reverse(pairs(res)))) do (scenario, r)
            δ_CL95 = [i.CL95 for i in r]

            # Smooth interpolation of the limit, no overshooting
            δ_CL95_smooth = PCHIPInterpolation(δ_CL95, ks_plot)
            δ_CL95_smooth_values = δ_CL95_smooth.(ks_plot_smooth)

            # 95% CL band (fill from lower limit up to truth)
            p_band = band!(
                ax, reverse(ks_plot_smooth), ones(length(ks_plot_smooth)), 1 .- δ_CL95_smooth_values;
                color = scenario_attrs[scenario][:color], alpha = 0.5
            )

            # Limit curves
            lines!(ax, reverse(ks_plot_smooth), 1 .- δ_CL95_smooth_values; scenario_attrs[scenario]..., linewidth = 1.5)
            band_line = LineElement(;
                scenario_attrs[scenario]..., linewidth = 1.5,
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
    end

    Legend(
        f[2, 2],
        [[p_data], reverse(excl_el)],
        [["Data"], ["Conservative", "Moderate", "Aggressive"]],
        [nothing, "Scenarios"];
        position = :rb, nbanks = 1, orientation = :vertical, groupgap = 3
    )

    save(joinpath(resultdir, "05-delta-profile-gaussian=$gaussian_analysis.pdf"), f; backend = CairoMakie, pt_per_unit = 1)
end
# %%
using Printf
let
    i_m = 2
    β = βs[i_m]
    γ = γs[i_m]
    f = Figure(size = (440, 280); fontsize = 11, palette = (; color = Makie.ColorSchemes.batlow10))
    ax = Makie.Axis(
        f[1, 1];
        xscale = log10,
        xlabel = L"k \quad \left[h\;\mathrm{Mpc}^{-1}\right]",
        ylabel = L"T^2(k)",
        yticks = 0.0:0.1:1.0,
        xticks = [1.0e-1, 1.0e0, 1.0e1, 1.0e2],
        xminorticksvisible = true, xminorgridvisible = true,
        xminorticks = IntervalsBetween(9),
        limits = ((1.0e-1, 1.0e2), (0.0, 1.05)),
    )

    for i in 1:15
        α = results[i_m][:conservative][i][:α]
        δ = results[i_m][:conservative][i][:CL95]
        if δ > 0.1
            lines!(ax, kslin, LyαTopEFT.T_αβγδ.(kslin, α, β, γ, δ); label = L"\alpha = %$(@sprintf(\"%1.2f\",α)),\; \delta = %$(@sprintf(\"%1.2f\", δ))")
        end
    end
    axislegend(ax; position = :lb, nbanks = 5, labelsize = 9, rowgap = 0, orientation = :horizontal)
    save(joinpath(resultdir, "05-example-ps-suppression.pdf"), f; backend = CairoMakie, pt_per_unit = 1)
end
