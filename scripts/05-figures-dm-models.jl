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
    f = Figure(size = 0.9 .* (440, 250); fontsize = 11)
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
    f = Figure(size = (0.9 * 440, 320); fontsize = 11)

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
        if β == β_wdm
            p = lines!(ax, ks_fg, 1 .- δs_itp.(ks_fg); color = :blueviolet, linewidth = 1.5, linestyle = :dash)
            translate!(p, 0, 0, 100)
            p
        else
            idx = β < β_wdm ? i + 2 : i + 1
            lines!(ax, ks_fg, 1 .- δs_itp.(ks_fg); color = cgrad(:Blues_6; categorical = true)[idx], linewidth = 1)
        end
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
        if γ == γ_wdm
            p = lines!(ax2, ks_fg, 1 .- δs_itp.(ks_fg); color = :blueviolet, linewidth = 1.5, linestyle = :dash)
            translate!(p, 0, 0, 100)
            p
        else
            idx = γ < γ_wdm ? i + 2 : i + 1
            lines!(ax2, ks_fg, 1 .- δs_itp.(ks_fg); color = cgrad(:Oranges_6; categorical = true)[idx], linewidth = 1)
        end
    end

    Legend(
        f[1, 2],
        plot_eft,
        [@sprintf("β = %+.2f", β) |> latexstring for β in βs],
        @sprintf("γ = %+.2f", γ_wdm) |> latexstring,
        nbanks = 1, orientation = :vertical, labelsize = 9, tellheight = true, tellwidth = true, rowgap = -5
    )
    Legend(
        f[2, 2], plot_eft2,
        [@sprintf("γ = %+.2f", γ) |> latexstring for γ in γs],
        @sprintf("β = %+.2f", β_wdm) |> latexstring;
        nbanks = 1, orientation = :vertical, labelsize = 9, tellheight = true, tellwidth = true, rowgap = -5
    )

    linkxaxes!(ax, ax2)

    save(joinpath(resultdir, "05-delta-profile-compare-shapes.pdf"), f; backend = CairoMakie, pt_per_unit = 1)
    f
end

# %% Plot forecast
let
    f = Figure(size = (0.9 * 440, 250); fontsize = 11)

    axs = map(1:2) do i
        ax = Makie.Axis(
            f[1, i];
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
            f[1, i];
            xaxisposition = :top, xscale = log10,
            xlabel = L"\alpha \quad \left[\mathrm{Mpc}\;h^{-1}\right]",
            xticks = LogTicks(-2:1), xgridvisible = false, xminorticksvisible = true, xminorticks = IntervalsBetween(9), xreversed = true
        )
        hidespines!(axtop)
        hideydecorations!(axtop)
        xlims!(axtop, 1.0e1, 1 / 40)

        _add_datamarker(ax)
        ax
    end
    hideydecorations!(axs[2]; grid = false, minorgrid = false)
    linkaxes!(axs...)

    plots = map(enumerate([:conservative, :moderate])) do (i, scenario)
        map(enumerate([results_forecast[scenario], results_wdm[scenario]])) do (j, r)
            αs, δs, _ = extract(r)
            ks = reverse(1 ./ αs)
            ks_fg = logrange(extrema(ks)..., length = 1000)
            # Smooth interpolation of the limit, no overshooting
            δs_itp = pchip_interp(ks, reverse(δs))

            attrs = j != 1 ? scenario_attrs[scenario] : (; color = :black, linewidth = 1)
            # Fill band
            p_band = band!(axs[i], ks_fg, ones(length(ks_fg)), 1 .- δs_itp(ks_fg); color = attrs[:color], alpha = 0.5)
            # Limit curves
            lines!(axs[i], ks_fg, 1 .- δs_itp(ks_fg); color = attrs[:color], linewidth = 1)
            # Construct Legend Element manually
            band_line = LineElement(; color = attrs[:color], points = Point2f[(0, 0), (1, 0)])

            [p_band, band_line]
        end
    end

    Legend(
        f[2, 1:2],
        [plots[1][2], plots[2][2], plots[1][1]],
        ["Conservative", "Moderate", L"%$forecast_factor \times 𝚺_\mathrm{DESI}"],
        orientation = :horizontal, framevisible = false
    )

    save(joinpath(resultdir, "05-delta-profile-forecast.pdf"), f; backend = CairoMakie, pt_per_unit = 1)
    # f
end

# %%
let
    f = Figure(size = (440, 280); fontsize = 11, palette = (; color = Makie.ColorSchemes.batlow10))
    ax = Makie.Axis(
        f[2, 1];
        xscale = log10,
        xlabel = L"k \quad \left[h\;\mathrm{Mpc}^{-1}\right]",
        ylabel = L"T^2(k)",
        yticks = 0.0:0.1:1.0,
        xticks = LogTicks(-2:2),
        xminorticksvisible = true, xminorgridvisible = true,
        xminorticks = IntervalsBetween(9),
        limits = ((1.0e-2, 1.0e2), (0.0, 1.05)),
    )

    for i in 1:2:16
        α = results_wdm[:conservative][end - i].param[:α]
        δ = results_wdm[:conservative][end - i].param[:δ]
        # if δ > 0.1
        lines!(ax, kslin, T_αβγδ.(kslin, α, β_wdm, γ_wdm, δ) .^ 2; linewidth = 1, label = L"\alpha = %$(@sprintf(\"%1.2f\",α)),\; \delta = %$(@sprintf(\"%1.2f\", δ))")
        # end
    end
    text!(
        ax, 0, 0,
        text = L"\mathbf{𝜷 = %$(round(β_wdm; sigdigits = 3)), \; 𝜸 = %$(round(γ_wdm; sigdigits = 3))}",
        fontsize = 11, space = :relative, offset = (3, 0.5), align = (:left, :bottom)
    )
    Legend(
        f[1, 1], ax;
        nbanks = 4, labelsize = 6, colgap = 5, rowgap = -5, orientation = :horizontal,
        padding = (6, 6, 0, 6), framevisible = false, position = :cb, tellheight = true, valign = :bottom
    )

    axβγ = Makie.Axis(
        f[2, 2];
        xscale = log10,
        xlabel = L"k \quad \left[h\;\mathrm{Mpc}^{-1}\right]",
        ylabel = L"T^2(k)",
        yticks = 0.0:0.1:1.0,
        xticks = LogTicks(-2:2),
        xminorticksvisible = true, xminorgridvisible = true,
        xminorticks = IntervalsBetween(9),
        limits = ((1.0e-2, 1.0e2), (0.0, 1.05)),
    )
    hideydecorations!(axβγ; grid = false, minorgrid = false)
    linkaxes!(ax, axβγ)

    α = 1 / 2
    δ = 0.7
    elements_β = map(enumerate(filter(!=(β_wdm), βs))) do (i, β)
        label = L"\beta = %$(@sprintf(\"%1.2f\",β)),\; \gamma = %$(@sprintf(\"%1.2f\", γ_wdm))"
        lines!(
                axβγ, kslin, T_αβγδ.(kslin, α, β, γ_wdm, δ) .^ 2; linewidth = 1,
                label = label,
                color = cgrad(:Blues_6; categorical = true)[i + 2]
            ), label
    end
    elements_γ = map(enumerate(filter(!=(γ_wdm), γs))) do (i, γ)
        label = L"\beta = %$(@sprintf(\"%1.2f\",β_wdm)),\; \gamma = %$(@sprintf(\"%1.2f\", γ))"
        lines!(
                axβγ, kslin, T_αβγδ.(kslin, α, β_wdm, γ, δ) .^ 2; linewidth = 1,
                label = label,
                color = cgrad(:Oranges_6; categorical = true)[i + 2]
            ), label
    end
    element_wdm = (lines!(axβγ, kslin, T_αβγδ.(kslin, α, β_wdm, γ_wdm, δ) .^ 2; linewidth = 1.5, color = :blueviolet, linestyle = :dash), L"\beta = %$(@sprintf(\"%1.2f\",β_wdm)),\; \gamma = %$(@sprintf(\"%1.2f\", γ_wdm))")

    text!(
        axβγ, 0, 0,
        text = L"\mathbf{𝜶 = %$(round(α; sigdigits = 3)), \; 𝜹 = %$(round(δ; sigdigits = 3))}";
        fontsize = 11, space = :relative, offset = (3, 0.5), align = (:left, :bottom)
    )
    Legend(
        f[1, 2],
        [[element_wdm |> first], Iterators.flatten(zip(elements_β, elements_γ)) .|> first],
        [[element_wdm |> last], Iterators.flatten(zip(elements_β, elements_γ)) .|> last],
        [nothing, nothing];
        position = :lb, nbanks = 2, labelsize = 6, colgap = 5, rowgap = -5, orientation = :vertical,
        padding = (6, 6, 0, -6), margin = (0, 0, 0, 0), framevisible = false, groupgap = 0, titlegap = -5, tellheight = true
    )
    rowgap!(f.layout, 5)
    save(joinpath(resultdir, "05-example-ps-suppression.pdf"), f; backend = CairoMakie, pt_per_unit = 1)
    f
end

# %%
