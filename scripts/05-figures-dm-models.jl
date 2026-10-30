# %% Setup
@info "Creating DM analysis figures..."
include("00-setup.jl")

# %% Load data
@info "Loading results from $(joinpath(resultdir, "03-delta-profile.jld2"))..."
@load joinpath(resultdir, "03-delta-profile.jld2") results_wdm results_shapes results_forecast βs γs β_wdm γ_wdm dm_models
shapedict = Dict(zip(dm_models, results_shapes))
data_mock, _ = load_data(:MOCK, zs, datadir = datadir; k_cuts = (q_min, q_max));

# %% Plot different scenarios
function _add_datamarker(ax; add_arrow = true)
    data_spans = [extrema(data_mock.qs[i] * lrm.velocity_conversions[i]) for i in eachindex(zs)]
    startpoint = Point2f(data_spans .|> first |> minimum, 2.0e-2)
    endpoint = Point2f(data_spans .|> last |> maximum, 2.0e-2)

    if add_arrow
        annotation!(
            ax, [startpoint], [endpoint];
            text = [""],
            path = Ann.Paths.Line(),
            style = Ann.Styles.WithText(
                Ann.Styles.LineArrow(head = Ann.Arrows.Head(length = 5), tail = Ann.Arrows.Head(length = 5));
                text = "Data", fontsize = 11
            ),
            labelspace = :data,
            shrink = (0.0, 0.0),
            color = :black, linewidth = 1
        )
    end

    vlines!(ax, [startpoint[1], endpoint[1]]; color = :black, alpha = 0.3, linestyle = :dash, linewidth = 1)
    return nothing
end

@info "Creating plots..."
let
    f = Figure(size = (0.9 * 440, 250); fontsize = 11)
    res = results_wdm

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
        xaxisposition = :top, xscale = log10,
        xlabel = L"\alpha \quad \left[\mathrm{Mpc}\;h^{-1}\right]",
        xticks = LogTicks(-2:1), xgridvisible = false, xminorticksvisible = true, xminorticks = IntervalsBetween(9), xreversed = true
    )
    hidespines!(axtop)
    hideydecorations!(axtop)
    xlims!(axtop, 1.0e1, 1 / 40)

    _add_datamarker(ax)

    plot_eft = map(collect(Iterators.reverse(pairs(res)))) do (scenario, r)
        αs, δs, _ = extract(r)
        ks = reverse(1 ./ αs)
        ks_fg = logrange(extrema(ks)..., length = 1000)
        # Smooth interpolation of the limit, no overshooting
        δs_itp = pchip_interp(ks, reverse(δs))

        # Fill band
        p_band = band!(ax, ks_fg, ones(length(ks_fg)), 1 .- δs_itp(ks_fg); color = scenario_attrs[scenario][:color], alpha = 0.7)
        # Limit curves
        lines!(ax, ks_fg, 1 .- δs_itp(ks_fg); scenario_attrs[scenario]..., linewidth = 1.5)
        # Construct Legend Element manually
        band_line = LineElement(; scenario_attrs[scenario]..., points = Point2f[(0, 0), (1, 0)])

        [p_band, band_line]
    end

    text!(ax, 1.0, 0.4; text = "Excluded", fontsize = 11, color = :white, align = (:center, :center))

    Legend(
        f[1, 2],
        reverse(plot_eft),
        ["Conservative", "Moderate", "Aggressive"],
        "Scenarios";
        position = :rb, nbanks = 1, orientation = :vertical, groupgap = 3,
    )

    save(joinpath(resultdir, "05-delta-profile.pdf"), f; backend = CairoMakie, pt_per_unit = 1)
    f
end

# %% Plot different shapes
let
    f = Figure(size = (440, 360); fontsize = 11)

    ax = Makie.Axis(
        f[1, 1];
        xscale = log10,
        yscale = log10,
        # xlabel = L"k_\mathrm{step} \quad \left[h\;\mathrm{Mpc}^{-1}\right]",
        ylabel = L"1 - \delta",
        yticks = LogTicks(-2:0),
        xticks = LogTicks(-1:2),
        xticksvisible = false, xticklabelsvisible = false,
        xminorticksvisible = false, xminorgridvisible = true,
        xminorticks = IntervalsBetween(9),
        yminorticksvisible = true, yminorgridvisible = true,
        yminorticks = IntervalsBetween(9),
        limits = ((1.0e-1, 4.0e1), (1.0e-2, 1.0)),
    )
    # Add secondary axis for the corresponding α
    axtop = Makie.Axis(
        f[1, 1];
        xaxisposition = :top, xscale = log10,
        xlabel = L"\alpha \quad \left[\mathrm{Mpc}\;h^{-1}\right]",
        xticks = LogTicks(-2:1), xgridvisible = false, xminorticksvisible = true, xminorticks = IntervalsBetween(9), xreversed = true
    )
    hidespines!(axtop)
    hideydecorations!(axtop)
    xlims!(axtop, 1.0e1, 1 / 40)

    _add_datamarker(ax; add_arrow = false)

    plot_eft = map(enumerate(βs)) do (i, β)
        r = shapedict[(; β, γ = γ_wdm)]
        αs, δs, _ = extract(r)
        ks = reverse(1 ./ αs)
        ks_fg = logrange(extrema(ks)..., length = 1000)
        # Smooth interpolation of the limit, no overshooting
        δs_itp = pchip_interp(ks, reverse(δs))

        # Limit curves
        lines!(ax, ks_fg, 1 .- δs_itp.(ks_fg); color = Makie.ColorSchemes.nuuk10[2 * i - 1], linewidth = 1.5)
    end

    ax2 = Makie.Axis(
        f[2, 1];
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
    # axtop2 = Makie.Axis(
    #     f[2, 1];
    #     xaxisposition = :top,
    #     xscale = log10,
    #     xlabel = L"\alpha \quad \left[\mathrm{Mpc}\;h^{-1}\right]",
    #     xticks = reverse([1.0e-2, 1.0e-1, 1.0e0, 1.0e1]),
    #     xgridvisible = false
    # )
    # hidespines!(axtop2)
    # hideydecorations!(axtop2)
    # xlims!(axtop2, 1.0e1, 1 / 40)

    _add_datamarker(ax2)

    plot_eft2 = map(enumerate(γs)) do (i, γ)
        r = shapedict[(; β = β_wdm, γ)]
        αs, δs, _ = extract(r)
        ks = reverse(1 ./ αs)
        ks_fg = logrange(extrema(ks)..., length = 1000)
        # Smooth interpolation of the limit, no overshooting
        δs_itp = pchip_interp(ks, reverse(δs))

        # Limit curves
        lines!(ax2, ks_fg, 1 .- δs_itp.(ks_fg); color = Makie.ColorSchemes.bamako10[2 * i - 1], linewidth = 1.5)
    end

    Legend(
        f[1, 2],
        plot_eft,
        [@sprintf("β = %+.2f", β) |> latexstring for β in βs],
        @sprintf("γ = %+.2f", γ_wdm) |> latexstring,
        nbanks = 1, orientation = :vertical, labelsize = 9, tellheight = true, tellwidth = true, rowgap = 0
    )
    Legend(
        f[2, 2], plot_eft2,
        [@sprintf("γ = %+.2f", γ) |> latexstring for γ in γs],
        @sprintf("β = %+.2f", β_wdm) |> latexstring;
        nbanks = 1, orientation = :vertical, labelsize = 9, tellheight = true, tellwidth = true, rowgap = 0
    )

    linkxaxes!(ax, ax2)

    save(joinpath(resultdir, "05-delta-profile-compare-shapes.pdf"), f; backend = CairoMakie, pt_per_unit = 1)
    f
end

# %% Plot forecast
let
    f = Figure(size = (0.8 * 440, 250); fontsize = 11)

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
        xaxisposition = :top, xscale = log10,
        xlabel = L"\alpha \quad \left[\mathrm{Mpc}\;h^{-1}\right]",
        xticks = LogTicks(-2:1), xgridvisible = false, xminorticksvisible = true, xminorticks = IntervalsBetween(9), xreversed = true
    )
    hidespines!(axtop)
    hideydecorations!(axtop)
    xlims!(axtop, 1.0e1, 1 / 40)

    _add_datamarker(ax)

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

    plot_moderate = let scenario = :moderate, r = results_wdm[scenario]
        αs, δs, _ = extract(r)
        ks = reverse(1 ./ αs)
        ks_fg = logrange(extrema(ks)..., length = 1000)
        # Smooth interpolation of the limit, no overshooting
        δs_itp = pchip_interp(ks, reverse(δs))

        # Fill band
        p_band = band!(ax, ks_fg, ones(length(ks_fg)), 1 .- δs_itp(ks_fg); color = color = scenario_attrs[scenario][:color], alpha = 0.7)
        # Limit curves
        lines!(ax, ks_fg, 1 .- δs_itp(ks_fg); scenario_attrs[scenario]..., linewidth = 1.5)
        # Construct Legend Element manually
        band_line = LineElement(; scenario_attrs[scenario]..., points = Point2f[(0, 1.0), (1, 1.0)])

        [p_band, band_line]
    end

    axislegend(
        ax,
        [plot_moderate, plot_forecast],
        [L"1.0 \times 𝚺_\mathrm{DESI}", L"0.5\times 𝚺_\mathrm{DESI}"],
        position = :rb, nbanks = 1, orientation = :vertical, groupgap = 3,
    )

    save(joinpath(resultdir, "05-delta-profile-forecast.pdf"), f; backend = CairoMakie, pt_per_unit = 1)
    f
end

# %%
let
    f = Figure(size = (500, 280); fontsize = 11, palette = (; color = Makie.ColorSchemes.batlow10))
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
        α = results_wdm[:conservative][i].param[:α]
        δ = results_wdm[:conservative][i].param[:δ]
        if δ > 0.1
            lines!(ax, kslin, T_αβγδ.(kslin, α, β_wdm, γ_wdm, δ) .^ 2; label = L"\alpha = %$(@sprintf(\"%1.2f\",α)),\; \delta = %$(@sprintf(\"%1.2f\", δ))")
        end
    end
    axislegend(ax, L"\beta = %$(round(β_wdm; sigdigits = 3)), \; \gamma = %$(round(γ_wdm; sigdigits = 3))"; position = :lb, nbanks = 5, labelsize = 9, titlesize = 9, titlegap = 0, columngap = 3, rowgap = 0, orientation = :horizontal)
    save(joinpath(resultdir, "05-example-ps-suppression.pdf"), f; backend = CairoMakie, pt_per_unit = 1)
    f
end

# %%
