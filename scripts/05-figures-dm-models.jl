# %% Setup
@info "Creating DM analysis figures..."
include("00-setup.jl")

# %% Load data
@info "Loading results from $(joinpath(resultdir, "03-delta-profile.jld2"))..."
@load joinpath(resultdir, "03-delta-profile.jld2") results results_forecast
data_mock, _ = load_data(:MOCK, zs, datadir = datadir; k_cuts = (q_min, q_max));

# %% Plot different scenarios
@info "Creating plots..."
let
    f = Figure(size = (440, 250); fontsize = 11)
    let i = 2
        res = results[i]
        β = βs[i]
        γ = γs[i]

        ax = Makie.Axis(
            f[1, 1];
            xscale = log10,
            yscale = log10,
            xlabel = L"k_\mathrm{step} \quad \left[h\;\mathrm{Mpc}^{-1}\right]",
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
        axtop = Makie.Axis(
            f[1, 1];
            xaxisposition = :top,
            xscale = log10,
            xlabel = L"\alpha \quad \left[\mathrm{Mpc}\;h^{-1}\right]",
            xticks = reverse([1.0e-2, 1.0e-1, 1.0e0, 1.0e1]),
            xgridvisible = false
        )
        hidespines!(axtop)
        hideydecorations!(axtop)
        xlims!(axtop, 1.0e1, 1 / 40)

        data_spans = [extrema(data_mock.qs[i] * lrm.velocity_conversions[i]) for i in eachindex(zs)]
        p_data = vspan!(
            ax, data_spans .|> first |> minimum, data_spans .|> last |> maximum;
            color = Makie.ColorSchemes.batlowS[2], alpha = 0.5
        )

        plot_eft = map(collect(Iterators.reverse(pairs(res)))) do (scenario, r)
            αs, δs, _ = extract(r)
            ks = reverse(1 ./ αs)
            ks_fg = logrange(extrema(ks)..., length = 1000)
            # Smooth interpolation of the limit, no overshooting
            δs_itp = pchip_interp(ks, reverse(δs))

            # Fill band
            p_band = band!(ax, ks_fg, ones(length(ks_fg)), 1 .- δs_itp(ks_fg); color = color = scenario_attrs[scenario][:color], alpha = 0.5)
            # Limit curves
            lines!(ax, ks_fg, 1 .- δs_itp(ks_fg); scenario_attrs[scenario]..., linewidth = 1.5)
            # Construct Legend Element manually
            band_line = LineElement(; scenario_attrs[scenario]..., points = Point2f[(0, 1.0), (1, 1.0)])

            [p_band, band_line]
        end

        # Dummy legend
        axislegend(
            ax, [PolyElement(color = :transparent)], [L"\beta \approx %$(round(β; sigdigits = 2)), \; \gamma \approx %$(round(γ; sigdigits = 2))"];
            position = :lt, patchsize = (0, 0), patchlabelgap = 0,
        )

        Legend(
            f[1, 2],
            [[p_data], reverse(plot_eft)],
            [["Data"], ["Conservative", "Moderate", "Aggressive"]],
            [nothing, "Scenarios"];
            position = :rb, nbanks = 1, orientation = :vertical, groupgap = 3,
        )
    end

    save(joinpath(resultdir, "05-delta-profile.pdf"), f; backend = CairoMakie, pt_per_unit = 1)
    f
end

# %% Plot different shapes
let
    f = Figure(size = (440, 250); fontsize = 11)
    ax = Makie.Axis(
        f[1, 1];
        xscale = log10,
        yscale = log10,
        xlabel = L"k_\mathrm{step} \quad \left[h\;\mathrm{Mpc}^{-1}\right]",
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
    axtop = Makie.Axis(
        f[1, 1];
        xaxisposition = :top,
        xscale = log10,
        xlabel = L"\alpha \quad \left[\mathrm{Mpc}\;h^{-1}\right]",
        xticks = reverse([1.0e-2, 1.0e-1, 1.0e0, 1.0e1]),
        xgridvisible = false
    )
    hidespines!(axtop)
    hideydecorations!(axtop)
    xlims!(axtop, 1.0e1, 1 / 40)

    data_spans = [extrema(data_mock.qs[i] * lrm.velocity_conversions[i]) for i in eachindex(zs)]
    p_data = vspan!(
        ax, data_spans .|> first |> minimum, data_spans .|> last |> maximum;
        color = Makie.ColorSchemes.batlowS[2], alpha = 0.5
    )

    plot_eft = map(eachindex(results)) do i
        res = results[i]

        let scenario = :moderate, r = res[scenario]
            αs, δs, _ = extract(r)
            ks = reverse(1 ./ αs)
            ks_fg = logrange(extrema(ks)..., length = 1000)
            # Smooth interpolation of the limit, no overshooting
            δs_itp = pchip_interp(ks, reverse(δs))

            color = Cycled(i + 2)

            # Limit curves
            l = lines!(ax, ks_fg, 1 .- δs_itp.(ks_fg); color = color, linewidth = 1.5)
        end
    end

    axislegend(
        ax, [PolyElement(color = :transparent)], ["Moderate"];
        position = :lt, patchsize = (0, 0), patchlabelgap = 0,
    )
    Legend(
        f[1, 2],
        [[p_data], plot_eft],
        [["Data"], [L"\beta \approx %$(round(βs[i]; sigdigits = 2)), \; \gamma \approx %$(round(γs[i]; sigdigits = 2))" for i in eachindex(results)]],
        [nothing, "Shapes"];
        position = :rb, nbanks = 1, orientation = :vertical, groupgap = 3,
    )

    save(joinpath(resultdir, "05-delta-profile-compare-shapes.pdf"), f; backend = CairoMakie, pt_per_unit = 1)
    f
end

# %% Plot forecast
let
    f = Figure(size = (440, 250); fontsize = 11)
    let i = 2
        res = results[i]
        β = βs[i]
        γ = γs[i]

        ax = Makie.Axis(
            f[1, 1];
            xscale = log10,
            yscale = log10,
            xlabel = L"k_\mathrm{step} \quad \left[h\;\mathrm{Mpc}^{-1}\right]",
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
        axtop = Makie.Axis(
            f[1, 1];
            xaxisposition = :top,
            xscale = log10,
            xlabel = L"\alpha \quad \left[\mathrm{Mpc}\;h^{-1}\right]",
            xticks = reverse([1.0e-2, 1.0e-1, 1.0e0, 1.0e1]),
            xgridvisible = false
        )
        hidespines!(axtop)
        hideydecorations!(axtop)
        xlims!(axtop, 1.0e1, 1 / 40)

        # Mark the data region
        data_spans = [extrema(data_mock.qs[i] * lrm.velocity_conversions[i]) for i in eachindex(zs)]
        p_data = vspan!(
            ax, data_spans .|> first |> minimum, data_spans .|> last |> maximum;
            color = Makie.ColorSchemes.batlowS[2], alpha = 0.5
        )

        plot_forecast = let scenario = :forecast, r = results_forecast
            αs, δs, _ = extract(r)
            ks = reverse(1 ./ αs)
            ks_fg = logrange(extrema(ks)..., length = 1000)
            # Smooth interpolation of the limit, no overshooting
            δs_itp = pchip_interp(ks, reverse(δs))

            # Fill band
            p_band = band!(ax, ks_fg, ones(length(ks_fg)), 1 .- δs_itp(ks_fg); color = color = scenario_attrs[scenario][:color], alpha = 0.5)
            # Limit curves
            lines!(ax, ks_fg, 1 .- δs_itp(ks_fg); scenario_attrs[scenario]..., linewidth = 1.5)
            # Construct Legend Element manually
            band_line = LineElement(; scenario_attrs[scenario]..., points = Point2f[(0, 1.0), (1, 1.0)])

            [p_band, band_line]
        end

        plot_moderate = let scenario = :moderate, r = res[scenario]
            αs, δs, _ = extract(r)
            ks = reverse(1 ./ αs)
            ks_fg = logrange(extrema(ks)..., length = 1000)
            # Smooth interpolation of the limit, no overshooting
            δs_itp = pchip_interp(ks, reverse(δs))

            # Fill band
            p_band = band!(ax, ks_fg, ones(length(ks_fg)), 1 .- δs_itp(ks_fg); color = color = scenario_attrs[scenario][:color], alpha = 0.5)
            # Limit curves
            lines!(ax, ks_fg, 1 .- δs_itp(ks_fg); scenario_attrs[scenario]..., linewidth = 1.5)
            # Construct Legend Element manually
            band_line = LineElement(; scenario_attrs[scenario]..., points = Point2f[(0, 1.0), (1, 1.0)])

            [p_band, band_line]
        end


        axislegend(
            ax, [PolyElement(color = :transparent)], [L"\beta \approx %$(round(β; sigdigits = 2)), \; \gamma \approx %$(round(γ; sigdigits = 2))"];
            position = :lt, patchsize = (0, 0), patchlabelgap = 0,
        )

        Legend(
            f[1, 2],
            [[p_data], [plot_moderate, plot_forecast]],
            [["Data"], [L"𝚺_\mathrm{DESI}", L"0.5\times 𝚺_\mathrm{DESI}"]],
            [nothing, "EFT (Moderate)"];
            position = :rb, nbanks = 1, orientation = :vertical, groupgap = 3,
        )
    end

    save(joinpath(resultdir, "05-delta-profile-forecast.pdf"), f; backend = CairoMakie, pt_per_unit = 1)
    f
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

    for i in 1:14
        α = results[i_m][:conservative][i].param[:α]
        δ = results[i_m][:conservative][i].param[:δ]
        if δ > 0.1
            lines!(ax, kslin, T_αβγδ.(kslin, α, β, γ, δ) .^ 2; label = L"\alpha = %$(@sprintf(\"%1.2f\",α)),\; \delta = %$(@sprintf(\"%1.2f\", δ))")
        end
    end
    axislegend(ax, L"\beta \approx %$(round(βs[i_m]; sigdigits = 2)), \; \gamma \approx %$(round(γs[i_m]; sigdigits = 2))"; position = :lb, nbanks = 5, labelsize = 9, titlesize = 9, titlegap = 0, columngap = 3, rowgap = 0, orientation = :horizontal)
    save(joinpath(resultdir, "05-example-ps-suppression.pdf"), f; backend = CairoMakie, pt_per_unit = 1)
    f
end
