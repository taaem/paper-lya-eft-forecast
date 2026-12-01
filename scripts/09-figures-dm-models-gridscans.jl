# %%
include("00-setup.jl")
@load joinpath(resultdir, "08-dm-mock-scan.jld2") results_αδ results_βγ pg_αδ pg_βγ models scenarios αs δs βs γs β_wdm γ_wdm

@load joinpath(resultdir, "08-truth-lp.jld2") lp_truth
# %%
@info "Plotting results..."
levels = [contour_sigma(n)^2 for n in CONTOUR_SIGMAS]

map([:moderate, :aggressive]) do scenario
    dataset = ("current", "forecast")
    threshold = 1
    m = models[1]
    open(joinpath(resultdir, "09-profiled-intervals-$scenario.txt"), "w") do io
        map(enumerate(dataset)) do (i, d)
            Δχ²αδ = -2(extract(results_αδ[scenario][1][i])[3] .- lp_truth[scenario][1][i])
            Δχ²βγ = -2(extract(results_βγ[scenario][1][i])[3] .- lp_truth[scenario][1][i])

            lsαδ = Contour.lines(Contour.contour(log.(αs), δs, Δχ²αδ, threshold))
            lsβγ = Contour.lines(Contour.contour(βs, γs, Δχ²βγ, threshold))

            αbound, δbound = let l = first(lsαδ)
                x, y = Contour.coordinates(l)
                (exp.((minimum(x), maximum(x))), (minimum(y), maximum(y)))
            end
            βbound, γbound = let l = first(lsβγ)
                x, y = Contour.coordinates(l)
                ((minimum(x), maximum(x)), (minimum(y), maximum(y)))
            end

            @info "Profiled Δχ² for $(scenario) mock case $i:" αbound δbound γbound βbound
            for (p, (lo, hi)) in pairs((; α = αbound, δ = δbound, β = βbound, γ = γbound))
                println(io, join((d, p, m[p], lo, hi, hi - m[p], m[p] - lo), '\t'))
            end
        end
    end
end;

function plot_αδ!(pos, results, m = nothing; legend = true, lp_ref = nothing)
    g = GridLayout(pos)
    ax = Makie.Axis(
        g[1, 1];
        ylabel = L"1 - \delta", xlabel = L"k_\text{step}\quad\left[h\;\mathrm{Mpc}^{-1}\right]", #xlabel = L"\alpha \quad \left[\mathrm{Mpc}\;h^{-1}\right]",
        xscale = log10, xticks = LogTicks(-2:2), xminorticksvisible = true, xminorticks = IntervalsBetween(9), xticksmirrored = false,
        # yscale = log10, yminorticks = IntervalsBetween(9),
        yscale = log10, yticks = LogTicks(-3:1), yminorticksvisible = true, yminorticks = vcat(3.0e-2:0.01:0.1, 0.2:0.1:(1 - minimum(δs))),
        limits = (extrema(1 ./ αs), (2.999e-2, 1 - minimum(δs))),
        aspect = AxisAspect(1)
    )

    axtop = Makie.Axis(
        g[1, 1];
        xaxisposition = :top, xscale = log10,
        xlabel = L"\alpha \quad \left[\mathrm{Mpc}\;h^{-1}\right]",
        xticks = LogTicks(-2:1), xgridvisible = false, xminorticksvisible = true, xminorticks = IntervalsBetween(9), xticksmirrored = false,
        aspect = AxisAspect(1)
    )
    hidespines!(axtop)
    hideydecorations!(axtop)
    xlims!(axtop, αs |> extrema |> reverse)

    data = map(eachindex(scenarios)) do i
        x, y, lps = extract(results[i])
        Δχ² = -2 .* (lps .- (isnothing(lp_ref) ? maximum(lps) : lp_ref[i]))
        Δχ² = imfilter(Δχ², Kernel.gaussian((1.0, 1.0)), "replicate")
        isnothing(lp_ref) && (Δχ² .-= minimum(Δχ²))
        x, y, Δχ² = let
            _x = logrange(extrema(1 ./ x)..., length = 500)
            # Log-spaced from the lower axis limit: 1 - δ = 0 would map to -Inf on the log axis and break contourf
            _y = logrange(2.5e-2, 1 - minimum(δs), length = 500)
            _Δχ² = linear_interp((log10.(1 ./ αs), sort(1 .- δs)), reverse(Δχ², dims = 2), Iterators.product(log10.(_x), _y) |> collect)
            _x, _y, _Δχ²
        end

    end

    foreach(Iterators.reverse(enumerate(levels))) do (i, level)
        foreach(scenarios, data) do (scenario, _), d
            x, y, Δχ² = d
            colors = DEFAULT_COLORS[scenario]
            contourf!(ax, x, y, Δχ²; levels = [-1, level], colormap = [i == 1 ? colors[:contourf] : lighten(colors[:contourf], CONTOUR_LIGHTENING)], alpha = REFERENCE_ALPHA)
        end
    end

    foreach(scenarios, data) do (scenario, _), d
        x, y, Δχ² = d
        colors = DEFAULT_COLORS[scenario]
        contour!(ax, x, y, Δχ²; levels = levels[2:2], color = colors[:lines])
    end

    annotation!(
        ax, [Point2f(0.18, 3.0e-2)], [Point2f(0.18, 0.06)];
        text = [""],
        path = Ann.Paths.Line(),
        style = Ann.Styles.WithText(
            Ann.Styles.LineArrow(head = nothing, tail = Ann.Arrows.Head(length = 5));
            text = Makie.rich("ΛCDM", color = (:black, 0.8)), fontsize = 8, offset = 2.0
        ),
        labelspace = :data,
        color = (:black, 0.5), linewidth = 1,
    )
    truth = nothing
    !isnothing(m) && (truth = scatter!(ax, 1 / m.α, 1 - m.δ; color = colorschemes[:tol_vibrant][1], strokecolor = :black, strokewidth = 0.4, markersize = 6, marker = :star5, label = "Mock truth"))
    legend && axislegend(ax; position = :rt, padding = (2, 8, 2, 2))
    return (ax, axtop, truth)
end

foreach(enumerate(models)) do (i, m)
    foreach(1:2) do j
        f = Figure(size = (0.6 * PLOT_DEFAULT_WIDTH, PLOT_DEFAULT_HEIGHT))
        plot_αδ!(f[1, 1], map(r -> r[i][j], results_αδ), m; lp_ref = map(l -> l[i][j], lp_truth))
        save("$resultdir/09-dm-mock-scan-αδ=$(m.δ)-$j.pdf", f; backend = CairoMakie, pt_per_unit = 1.0)
        display(f)
    end
end

# %%

function plot_βγ!(pos, results, m = nothing; legend = true, lp_ref = nothing)
    g = GridLayout(pos)
    ax = Makie.Axis(
        g[1, 1];
        ylabel = L"\gamma", xlabel = L"\beta",
        limits = ((-0.7, maximum(βs)), (minimum(γs), 0.7)),
        aspect = AxisAspect(1), xticks = WilkinsonTicks(10), yticks = WilkinsonTicks(10),
    )

    data = map(eachindex(scenarios)) do i
        x, y, lps = extract(results[i])
        Δχ² = -2 .* (lps .- (isnothing(lp_ref) ? maximum(lps) : lp_ref[i]))
        Δχ² = imfilter(Δχ², Kernel.gaussian((1.0, 1.0)), "replicate")
        isnothing(lp_ref) && (Δχ² .-= minimum(Δχ²))
        x, y, Δχ² = let
            _x = range(extrema(x)..., length = 500)
            _y = range(extrema(y)..., length = 500)
            _Δχ² = linear_interp((x, y), Δχ², Iterators.product(_x, _y) |> collect)
            _x, _y, _Δχ²
        end
    end

    foreach(Iterators.reverse(enumerate(levels))) do (i, level)
        foreach(scenarios, data) do (scenario, _), d
            x, y, Δχ² = d
            colors = DEFAULT_COLORS[scenario]
            contourf!(ax, x, y, Δχ²; levels = [-1, level], colormap = [i == 1 ? colors[:contourf] : lighten(colors[:contourf], CONTOUR_LIGHTENING)], alpha = REFERENCE_ALPHA)
        end
    end

    foreach(scenarios, data) do (scenario, _), d
        x, y, Δχ² = d
        colors = DEFAULT_COLORS[scenario]
        contour!(ax, x, y, Δχ²; levels = levels[2:2], color = colors[:lines])
    end

    ref = (; color = (:black, 0.5), linewidth = 0.8, linestyle = :dot)
    hlines!(ax, 0; ref...)
    vlines!(ax, 0; ref...)
    text!(ax, maximum(βs), 0; text = L"\Lambda\mathrm{CDM}", align = (:right, :bottom), offset = (-2, 0), fontsize = 8, color = (:black, 0.8))
    text!(ax, 0, minimum(γs); text = "Constant suppression", align = (:left, :bottom), rotation = π / 2, offset = (-0.8, 2), fontsize = 8, color = (:black, 0.8))
    truth = nothing
    !isnothing(m) && (truth = scatter!(ax, m.β, m.γ; color = colorschemes[:tol_vibrant][1], strokecolor = :black, strokewidth = 0.4, markersize = 6, marker = :star5, label = "Mock truth"))
    legend && axislegend(ax; position = :rb, padding = (2, 8, 2, 2))
    return (ax, truth)
end

foreach(enumerate(models)) do (i, m)
    foreach(1:2) do j
        f = Figure(size = (0.6 * PLOT_DEFAULT_WIDTH, PLOT_DEFAULT_HEIGHT))
        plot_βγ!(f[1, 1], map(r -> r[i][j], results_βγ), m; lp_ref = map(l -> l[i][j], lp_truth))
        save("$resultdir/09-dm-mock-scan-βγ-δ=$(m.δ)-$j.pdf", f)
        display(f)
    end
end

# %%
# Combined figure per mock: α–δ for the current DESI covariance (left) and the forecast (right).
# Both panels show all scenarios (colour), 68% (solid) and 95% (dashed) contours, Conservative filled.
datasets = [L"1.0\times𝚺_\text{DESI DR1}^\text{1D‐Lyα}", L"%$forecast_factor \times 𝚺_\text{DESI DR1}^\text{1D‐Lyα}"]
foreach(enumerate(models)) do (i, model)
    f = Figure(size = (0.85 * PLOT_DEFAULT_WIDTH, 1.7 * PLOT_DEFAULT_HEIGHT))

    panelstop = [plot_αδ!(f[1, j], map(r -> r[i][j], results_αδ), model; legend = false) for j in eachindex(datasets)]
    panelsbottom = [plot_βγ!(f[2, j], map(r -> r[i][j], results_βγ), model; legend = false) for j in eachindex(datasets)]
    # Data set label inside each panel (bottom right is empty in both)
    foreach(((j, label),) -> text!(panelstop[j][1], 0.97, 0.03; text = label, space = :relative, align = (:right, :bottom)), enumerate(datasets))
    foreach(((j, label),) -> text!(panelsbottom[j][1], 0.97, 0.03; text = label, space = :relative, align = (:right, :bottom)), enumerate(datasets))

    # Shared y axis: tick labels and axis label only on the left panel
    linkaxes!(panelstop[1][1], panelstop[2][1])
    linkaxes!(panelsbottom[1][1], panelsbottom[2][1])
    hideydecorations!(panelstop[2][1]; ticks = false, minorticks = false)
    hideydecorations!(panelsbottom[2][1]; ticks = false, minorticks = false)

    # Legend matching the panels: scenario colours (Conservative with its fill), contour levels, mock truth
    scens = collect(keys(results_αδ))
    scenario_elements = map(scens) do s
        c = DEFAULT_COLORS[s][:contourf]
        PolyElement(color = c, alpha = REFERENCE_ALPHA)
    end
    Legend(
        f[3, 1:2],
        [scenario_elements..., MarkerElement(marker = :star5, color = colorschemes[:tol_vibrant][1], strokecolor = :black, strokewidth = 0.4, markersize = 9)],
        [[scenario_labels[s] for s in scens]..., "Mock truth"];
        orientation = :horizontal, tellheight = true, framevisible = false,
    )
    rowgap!(f.layout, 10)
    colgap!(f.layout, 20)
    resize_to_layout!(f)
    save("$resultdir/09-dm-mock-scan-combined-δ=$(model.δ).pdf", f)
    f
end

# %%
# foreach(enumerate(results_desi_αδ)) do (i, results)
#     f = Figure(size = (300, 250); fontsize = 11)
#     plot_αδ!(f[1, 1], results; legend = false)
#     save("$resultdir/08-dm-desi-scan-αδ-model-$i.pdf", f; backend = CairoMakie, pt_per_unit = 1.0)
#     display(f)
# end
