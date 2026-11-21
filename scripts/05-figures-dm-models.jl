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
    startpoint = Point2f(data_spans .|> first |> minimum, 3.8e-2)
    endpoint = Point2f(data_spans .|> last |> maximum, 3.8e-2)

    if add_arrow
        annotation!(
            ax, [startpoint], [endpoint];
            text = [""],
            path = Ann.Paths.Line(),
            style = Ann.Styles.LineArrow(head = Ann.Arrows.Head(length = 5), tail = Ann.Arrows.Head(length = 5)),
            labelspace = :data, shrink = (0.0, 0.0),
            color = (:black, 0.5), linewidth = 1
        )
        textlabel!(
            ax, geomean([startpoint.data[1], endpoint.data[1]]), endpoint.data[2];
            text = "1D-Lyα data", fontsize = 8, text_color = (:black, 0.8), strokewidth = 0, padding = (3, 3, 0, 0)
        )
    end

    vlines!(ax, [startpoint[1], endpoint[1]]; color = (:black, 0.5), linestyle = :dot, linewidth = 0.8)
    return nothing
end

@info "Creating plots..."
let
    f = Figure(size = (0.7 * PLOT_DEFAULT_WIDTH, PLOT_DEFAULT_HEIGHT), figure_padding = (3, 3, 3, 3))
    res = results_wdm

    ax = Makie.Axis(
        f[1, 1]; PLOT_EXCLUSION_PANEL...,
        xscale = log10, yscale = log10,
        xlabel = L"k_\mathrm{step} \quad \left[h\;\mathrm{Mpc}^{-1}\right]",
        ylabel = L"1 - \delta",
        yticks = LogTicks(-2:0), xticks = LogTicks(-1:2), xticksmirrored = false,
        xminorticks = IntervalsBetween(9), yminorticks = IntervalsBetween(9),
        limits = ((1.0e-1, 4.0e1), (2.999e-2, 1.0)),
    )
    # Add secondary axis for the corresponding α
    axtop = Makie.Axis(
        f[1, 1];
        xaxisposition = :top, xscale = log10,
        xlabel = L"\alpha \quad \left[\mathrm{Mpc}\;h^{-1}\right]", xticksmirrored = false,
        xticks = LogTicks(-2:1), xgridvisible = false, xminorticksvisible = true, xminorticks = IntervalsBetween(9), xreversed = true
    )
    hidespines!(axtop)
    hideydecorations!(axtop)
    xlims!(axtop, 1.0e1, 1 / 40)


    foreach(collect(Iterators.reverse(pairs(res)))) do (scenario, r)
        αs, δs, _ = extract(r)
        ks = reverse(1 ./ αs)
        ks_fg = logrange(extrema(ks)..., length = 1000)
        # Smooth interpolation of the limit, no overshooting
        δs_itp = pchip_interp(ks, reverse(δs))

        # Fill band
        band!(ax, ks_fg, ones(length(ks_fg)), 1 .- δs_itp(ks_fg); color = lighten(DEFAULT_COLORS[scenario][:contourf], CONTOUR_LIGHTENING), alpha = 1)
        # Limit curves
        lines!(ax, ks_fg, 1 .- δs_itp(ks_fg); color = DEFAULT_COLORS[scenario][:lines])
    end

    _add_datamarker(ax)
    lab = (; fontsize = 9, text_color = :black, strokewidth = 0, padding = 0)
    textlabel!(ax, 1.2, 0.4; text = "Conservative", lab..., background_color = lighten(DEFAULT_COLORS[:conservative][:contourf], CONTOUR_LIGHTENING))
    textlabel!(ax, 0.3, 0.13; text = "Moderate", lab..., background_color = lighten(DEFAULT_COLORS[:moderate][:contourf], CONTOUR_LIGHTENING))
    textlabel!(ax, 2.0, 0.062; text = "Aggressive", lab..., background_color = lighten(DEFAULT_COLORS[:aggressive][:contourf], CONTOUR_LIGHTENING))

    resize_to_layout!(f)
    save(joinpath(resultdir, "05-delta-profile.pdf"), f)
    f
end

# %% Plot different shapes
let
    f = Figure(figure_padding = (3, 3, 3, 3))

    ax = Makie.Axis(
        f[1, 1]; PLOT_EXCLUSION_PANEL...,
        xscale = log10,
        yscale = log10,
        xlabel = L"k_\mathrm{step} \quad \left[h\;\mathrm{Mpc}^{-1}\right]",
        ylabel = L"1 - \delta",
        yticks = LogTicks(-2:0),
        xticks = LogTicks(-1:2),
        xminorticks = IntervalsBetween(9), xticksmirrored = false,
        yminorticks = IntervalsBetween(9),
        limits = ((1.0e-1, 4.0e1), (2.999e-2, 1.0)),
    )
    # Add secondary axis for the corresponding α
    axtop = Makie.Axis(
        f[1, 1];
        xaxisposition = :top, xscale = log10,
        xlabel = L"\alpha \quad \left[\mathrm{Mpc}\;h^{-1}\right]",
        xticks = LogTicks(-2:1), xgridvisible = false, xminorticksvisible = true, xminorticks = IntervalsBetween(9), xreversed = true, xticksmirrored = false
    )
    hidespines!(axtop)
    hideydecorations!(axtop)
    xlims!(axtop, 1.0e1, 1 / 40)

    _add_datamarker(ax)

    plot_eft = map(enumerate(βs)) do (i, β)
        r = shapedict[(; β, γ = γ_wdm)]
        αs, δs, _ = extract(r)
        ks = reverse(1 ./ αs)
        ks_fg = logrange(extrema(ks)..., length = 1000)
        # Smooth interpolation of the limit, no overshooting
        δs_itp = pchip_interp(ks, reverse(δs))

        # Limit curves
        if β == β_wdm
            p = lines!(ax, ks_fg, 1 .- δs_itp.(ks_fg); color = :black, linewidth = 1.5, linestyle = :dash)
            translate!(p, 0, 0, 100)
            p
        else
            idx = β < β_wdm ? i + 2 : i + 1
            lines!(ax, ks_fg, 1 .- δs_itp.(ks_fg); color = cgrad(:Blues_6; categorical = true)[idx])
        end
    end

    ax2 = Makie.Axis(
        f[1, 2]; PLOT_EXCLUSION_PANEL...,
        xscale = log10,
        yscale = log10,
        xlabel = L"k_\mathrm{step} \quad \left[h\;\mathrm{Mpc}^{-1}\right]",
        # ylabel = L"1 - \delta",
        yticks = LogTicks(-2:0),
        xticks = LogTicks(-1:2),
        xminorticks = IntervalsBetween(9), xticksmirrored = false,
        yminorticks = IntervalsBetween(9), yticklabelsvisible = false,
        limits = ((1.0e-1, 4.0e1), (2.999e-2, 1.0)),
    )
    # Add secondary axis for the corresponding α
    axtop2 = Makie.Axis(
        f[1, 2];
        xaxisposition = :top, xscale = log10,
        xlabel = L"\alpha \quad \left[\mathrm{Mpc}\;h^{-1}\right]",
        xticks = LogTicks(-2:1), xgridvisible = false, xminorticksvisible = true, xminorticks = IntervalsBetween(9), xreversed = true, xticksmirrored = false
    )
    hidespines!(axtop2)
    hideydecorations!(axtop2)
    xlims!(axtop2, 1.0e1, 1 / 40)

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
            p = lines!(ax2, ks_fg, 1 .- δs_itp.(ks_fg); color = :black, linewidth = 1.5, linestyle = :dash)
            translate!(p, 0, 0, 100)
            p
        else
            idx = γ < γ_wdm ? i + 2 : i + 1
            lines!(ax2, ks_fg, 1 .- δs_itp.(ks_fg); color = cgrad(:Oranges_6; categorical = true)[idx])
        end
    end

    axislegend(
        ax, plot_eft, [@sprintf("β = %+.2f", β) |> latexstring for β in βs], @sprintf("\\gamma = %+.2f", γ_wdm) |> latexstring;
        position = :lt, padding = (8, 4, 0, 0), rowgap = 3
    )
    axislegend(
        ax2, plot_eft2, [@sprintf("γ = %+.2f", γ) |> latexstring for γ in γs], @sprintf("\\beta = %+.2f", β_wdm) |> latexstring,
        position = :lt, padding = (8, 4, 0, 0), rowgap = 3
    )

    text!(ax, 0.97, 0.03; space = :relative, text = "Moderate", align = (:right, :bottom))
    text!(ax2, 0.97, 0.03; space = :relative, text = "Moderate", align = (:right, :bottom))

    linkaxes!(ax, ax2)

    resize_to_layout!(f)
    save(joinpath(resultdir, "05-delta-profile-compare-shapes.pdf"), f)
    f
end

# %% Plot forecast
let
    f = Figure(figure_padding = (3, 3, 3, 3))

    axs = map(1:2) do i
        ax = Makie.Axis(
            f[1, i]; PLOT_EXCLUSION_PANEL...,
            xscale = log10,
            yscale = log10,
            xlabel = L"k_\mathrm{step} \quad \left[h\;\mathrm{Mpc}^{-1}\right]",
            ylabel = L"1 - \delta",
            yticks = LogTicks(-2:0),
            xticks = LogTicks(-1:2),
            xminorticks = IntervalsBetween(9), xticksmirrored = false,
            yminorticks = IntervalsBetween(9),
            limits = ((1.0e-1, 4.0e1), (2.999e-2, 1.0)),
        )
        # Add secondary axis for the corresponding α
        axtop = Makie.Axis(
            f[1, i];
            xaxisposition = :top, xscale = log10,
            xlabel = L"\alpha \quad \left[\mathrm{Mpc}\;h^{-1}\right]",
            xticks = LogTicks(-2:1), xgridvisible = false, xminorticksvisible = true, xminorticks = IntervalsBetween(9), xreversed = true, xticksmirrored = false
        )
        hidespines!(axtop)
        hideydecorations!(axtop)
        xlims!(axtop, 1.0e1, 1 / 40)

        ax
    end
    hideydecorations!(axs[2]; ticks = false, minorticks = false)
    linkaxes!(axs...)

    foreach(enumerate([:conservative, :moderate])) do (i, scenario)
        colors = DEFAULT_COLORS[scenario]
        plots = map(enumerate([results_forecast[scenario], results_wdm[scenario]])) do (j, r)
            αs, δs, _ = extract(r)
            ks = reverse(1 ./ αs)
            ks_fg = logrange(extrema(ks)..., length = 1000)
            # Smooth interpolation of the limit, no overshooting
            δs_itp = pchip_interp(ks, reverse(δs))

            # Fill band
            if j != 1
                p_band = band!(axs[i], ks_fg, ones(length(ks_fg)), 1 .- δs_itp(ks_fg); color = lighten(colors[:contourf], CONTOUR_LIGHTENING), alpha = 1.0)
                # Limit curves
                lines!(axs[i], ks_fg, 1 .- δs_itp(ks_fg); color = colors[:lines])
                # Construct Legend Element manually
                band_line = LineElement(; color = colors[:lines], points = Point2f[(0, 0), (1, 0)])
                [p_band, band_line]
            else
                lines!(axs[i], ks_fg, 1 .- δs_itp(ks_fg); color = colors[:alternative], linestyle = :dash)
            end
        end
        _add_datamarker(axs[i])
        text!(axs[i], 0.97, 0.03; space = :relative, text = titlecase(string(scenario)), align = (:right, :bottom))
        axislegend(
            axs[i],
            [plots[2], plots[1]],
            [L"1.0 \times 𝚺_\text{DESI DR1}^\text{1D‐Lyα}", L"%$forecast_factor \times 𝚺_\text{DESI DR1}^\text{1D‐Lyα}"],
            position = :lt, framevisible = true, patchsize = (13, 13), rowgap = 3
        )
    end

    resize_to_layout!(f)
    save(joinpath(resultdir, "05-delta-profile-forecast.pdf"), f)
    f
end

# %%
let
    f = Figure(palette = (; color = zcolor(8)))
    ax = Makie.Axis(
        f[2, 1];
        xscale = log10,
        xlabel = L"k \quad \left[h\;\mathrm{Mpc}^{-1}\right]",
        ylabel = L"T^2(k)",
        yticks = 0.0:0.1:1.0,
        xticks = LogTicks(-2:2),
        xminorticks = IntervalsBetween(9),
        limits = ((1.0e-2, 0.5e2), (0.0, 1.05)),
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
        text = L"\beta = %$(round(β_wdm; sigdigits = 3)), \; \gamma = %$(round(γ_wdm; sigdigits = 3))",
        space = :relative, offset = (5, 5), align = (:left, :bottom)
    )
    Legend(
        f[1, 1], ax;
        nbanks = 4, orientation = :horizontal, labelsize = 8,
        position = :cb, tellheight = true, valign = :bottom, tellwidth = false,
    )

    axβγ = Makie.Axis(
        f[2, 2];
        xscale = log10,
        xlabel = L"k \quad \left[h\;\mathrm{Mpc}^{-1}\right]",
        ylabel = L"T^2(k)",
        yticks = 0.0:0.1:1.0,
        xticks = LogTicks(-2:2),
        xminorticks = IntervalsBetween(9),
        limits = ((1.0e-2, 0.5e2), (0.0, 1.05)),
    )
    hideydecorations!(axβγ; ticks = false, minorticks = false)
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
    element_wdm = (lines!(axβγ, kslin, T_αβγδ.(kslin, α, β_wdm, γ_wdm, δ) .^ 2; linewidth = 1.5, color = :black, linestyle = :dash), L"\beta = %$(@sprintf(\"%1.2f\",β_wdm)),\; \gamma = %$(@sprintf(\"%1.2f\", γ_wdm))")

    text!(
        axβγ, 0, 0,
        text = L"\alpha = %$(round(α; sigdigits = 3)), \; \delta = %$(round(δ; sigdigits = 3))";
        space = :relative, offset = (5, 5), align = (:left, :bottom)
    )
    Legend(
        f[1, 2],
        [[element_wdm |> first], Iterators.flatten(zip(elements_β, elements_γ)) .|> first],
        [[element_wdm |> last], Iterators.flatten(zip(elements_β, elements_γ)) .|> last],
        [nothing, nothing];
        position = :lb, nbanks = 2, orientation = :vertical, labelsize = 8,
        framevisible = false, groupgap = 0, tellheight = true, tellwidth = false
    )
    rowgap!(f.layout, 5)
    save(joinpath(resultdir, "05-example-ps-suppression.pdf"), f)
    f
end

# %%
