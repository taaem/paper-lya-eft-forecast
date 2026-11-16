# %%
include("00-setup.jl")

# %%
data_mock_ref, fluxinput_ref = load_data(:MOCK, zs, datadir = datadir; k_cuts = (q_min, q_max))
data_desi = load_data(:DESI, zs, datadir = datadir, k_cuts = (q_min, q_max))
data_desi_forecast = scale_mock(data_desi)

# %%
models = [(; α = 1 / 2, β = β_wdm, γ = γ_wdm, δ = 0.7), (; α = 1 / 2, β = β_wdm, γ = γ_wdm, δ = 0.8)]
ps1d_raw = [(model_1D𝐏(model_lin𝐏_αβγδ(pslin), lrm) | m)() for m in models]

fluxinput = map(models, ps1d_raw) do model, ps1d
    mle = maximum_likelihood(
        fix(model_flux𝐏(data_mock_ref; model_1D𝐏 = model_1D𝐏(ps1d)), generate_model_params(fluxinput_ref)[filter(k -> !(k in (:α_F,)), keys(generate_model_params(fluxinput_ref)))]),
        LBFGS();
        initial_params = InitFromParams(generate_model_params(fluxinput_ref)),
        maxiters = 10_000
    )
    @info "Shifted" α_F = mle.params[@varname(α_F)]
    LymanFluxInput(
        ps1d,
        LymanBiasParameters(;
            α_β = fluxinput_ref.bias.β.α, γ_β = fluxinput_ref.bias.β.γ,
            α_F = mle.params[@varname(α_F)], γ_F = fluxinput_ref.bias.F.γ,
            α_ct = fluxinput_ref.bias.ct.α, γ_ct = fluxinput_ref.bias.ct.γ,
        ),
        fluxinput_ref.metals, fluxinput_ref.hcds
    )
end
# Build data tuple using the DESI covariance
data_mock = [LymanDataModel(data_desi; flux𝐏 = flux𝐏(data_desi, f)) for f in fluxinput]
data_mock_forecast = scale_mock.(data_mock)

# %%
map(data_mock, models) do data, m
    f = Figure(size = (440, 250); fontsize = 11, palette = (color = cgrad(:batlow, length(zs); categorical = true),), linewidth = 1.0)
    ax1 = Makie.Axis(
        f[1, 1];
        yscale = log10,
        xlabel = L"k \quad \left[\mathrm{s}\,\mathrm{km}^{-1}\right]",
        ylabel = L"k \; P_{\mathrm{1D}}(k) / \pi",
        limits = ((0.0, 0.03), (1.0e-2, 1.0e0)),
        yticks = LogTicks(-2:0),
        yminorticksvisible = true, yminorgridvisible = true,
        yminorticks = IntervalsBetween(9),
    )

    map(Iterators.reverse(enumerate(zs))) do (i_z, z)
        errorbars!(
            ax1,
            data.qs[i_z],
            data.qs[i_z] .* data.flux𝐏[i_z] / π,
            data.qs[i_z] .* data.σ[i_z] / π,
            whiskerwidth = 3,
            linewidth = 0.2,
            color = :black
        )
        scatter!(
            ax1,
            data.qs[i_z],
            data.qs[i_z] .* data.flux𝐏[i_z] / π,
            color = Cycled(i_z),
            strokecolor = :black,
            strokewidth = 0.2,
            markersize = 3,
        )
    end

    axislegend(
        ax1,
        [MarkerElement(marker = :circle, color = Cycled(i_z), strokecolor = :black, strokewidth = 0.5) for (i_z, z) in Iterators.reverse(enumerate(zs))],
        [L"z = %$(string(z))" for z in reverse(zs)];
        rowgap = 0, nbanks = 2, position = :lt, titlesize = 9, labelsize = 9, orientation = :horizontal
    )
    # colgap!(f.layout, 5)

    save("$resultdir/08-mock-ps1d-$(m.δ).pdf", f; backend = CairoMakie, pt_per_unit = 1.0)
    f
end

# %%
αs = 1 ./ logrange(1.0e-1, 1.0e1; length = 50)
δs = range(0.6, 1.0; length = 50)
βs = range(0, 10, length = 40)
γs = range(-10, 0, length = 40)
pg_αδ = [(; α, δ) for α in αs, δ in δs]
pg_βγ = [(; β, γ) for β in βs, γ in γs]

gs_αδ = GridScan(pg_αδ)
gs_βγ = GridScan(pg_βγ)

# %%
m = model_lin𝐏_αβγδ(pslin)

# %%
@info "Running parameter scan for" αs δs βs γs
params = generate_model_params.(fluxinput)
scenarios = (; conservative = (:conservative, MAP()), moderate = (:moderate, MAP()))

results_αδ = map(scenarios) do (scenario, estimator)
    @info "Computing α-δ scan" scenario estimator
    prior = prior_from_scenario.(scenario, params)
    map(enumerate(models)) do (i, (_, β, γ, _))
        @info β γ
        map([data_mock, data_mock_forecast]) do data
            gs_αδ(data[i], m; extra_vars = (; β, γ), model_1D𝐏_args = (lrm,), prior = prior[i], initial_params = params[i], maxiters = 10_000, estimator = estimator, solver = NewtonTrustRegion(initial_delta = 0.01), adtype = DI.SecondOrder(AutoForwardDiff(), AutoForwardDiff()))
        end
    end
end

results_βγ = map(scenarios) do (scenario, estimator)
    @info "Computing β-γ scan" scenario estimator
    prior = prior_from_scenario.(scenario, params)
    map(enumerate(models)) do (i, (α, _, _, δ))
        @info α δ
        map([data_mock, data_mock_forecast]) do data
            gs_βγ(data[i], m; extra_vars = (; α, δ), model_1D𝐏_args = (lrm,), prior = prior[i], initial_params = params[i], maxiters = 10_000, estimator = estimator, solver = NewtonTrustRegion(initial_delta = 0.01), adtype = DI.SecondOrder(AutoForwardDiff(), AutoForwardDiff()))
        end
    end
end


# @info "Running the DESI scan..."
# desi_models = [
#     merge(generate_model_params(MetalContaminants()), generate_model_params(HCDContaminants())),
#     generate_model_params(HCDContaminants()),
#     (;),
# ]

# desi_prior = merge(default_prior(), (; γ_ct = Uniform(-10, 10)))
# results_desi_αδ = map(desi_models) do model
#     m_desi = fix(model_flux𝐏(data_desi; model_1D𝐏 = model_1D𝐏(model_1D𝐏(model_lin𝐏(pslin), lrm)()), model_bias = LoopsInTheForest.model_bias(desi_prior), model_metals = model_metals = LoopsInTheForest.model_metals(desi_prior), model_hcds = LoopsInTheForest.model_hcds(desi_prior)), model)
#     mle_desi = maximum_likelihood(m_desi, LBFGS(); initial_params = InitFromParams(merge(generate_model_params(fluxinput_ref), (; α_ct = 9, γ_ct = 5))), maxiters = 50_000)
#     @info "MLE for DESI scan with model = $(model)" mle_desi
#     map([data_desi, data_desi_forecast]) do data
#         gs_αδ(data, m; extra_vars = (; β = β_wdm, γ = γ_wdm), model_1D𝐏_args = (lrm,), prior = desi_prior, fixed_params = model, initial_params = merge(NamedTuple(mle_desi.params), (; α_ct = 9, γ_ct = 5)), maxiters = 10_000, estimator = MLE(), solver = LBFGS())
#     end
# end

# %%
@info "Saving results to $(joinpath(resultdir, "08-dm-mock-scan.jld2"))..."
@save joinpath(resultdir, "08-dm-mock-scan.jld2") results_αδ = map(l1 -> map(l2 -> map(l3 -> LoopsInTheForest.slim.(l3), l2), l1), results_αδ) results_βγ = map(l1 -> map(l2 -> map(l3 -> LoopsInTheForest.slim.(l3), l2), l1), results_βγ) pg_αδ pg_βγ models scenarios αs δs βs γs β_wdm γ_wdm

# %%
@info "Plotting results..."
levels = [quantile(Chisq(2), 0.6827), quantile(Chisq(2), 0.9545)]
levelnames = ["1σ", "2σ"]
levelcolors = [:teal, :indigo]
levels_forecast = forecast_factor * levels
limitcolors = (; λcdm = :dodgerblue, constant = :violetred)

function plot_αδ!(pos, results, m = nothing; colorbar = true, legend = true, showΛCDM = false, level_labels = true)
    g = GridLayout(pos)
    ax = Makie.Axis(
        g[1, 1];
        ylabel = L"\delta", xlabel = L"k_\text{step}\quad\left[h\;\mathrm{Mpc}^{-1}\right]", #xlabel = L"\alpha \quad \left[\mathrm{Mpc}\;h^{-1}\right]",
        xscale = log10, xticks = LogTicks(-2:2), xminorticksvisible = true, xminorticks = IntervalsBetween(9),
        yreversed = true,
        limits = (extrema(1 ./ αs), round.(extrema(δs), digits = 1)),
        aspect = AxisAspect(1)
    )

    axtop = Makie.Axis(
        g[1, 1];
        xaxisposition = :top, xscale = log10,
        xlabel = L"\alpha \quad \left[\mathrm{Mpc}\;h^{-1}\right]",
        xticks = LogTicks(-2:1), xgridvisible = false, xminorticksvisible = true, xminorticks = IntervalsBetween(9),
        aspect = AxisAspect(1)
    )
    hidespines!(axtop)
    hideydecorations!(axtop)
    xlims!(axtop, αs |> extrema |> reverse)


    cmap = cgrad(:lajolla; rev = true)
    x, y, lps = extract(results[1])
    Δχ² = -2 .* (lps .- maximum(lps))
    Δχ² = imfilter(Δχ², Kernel.gaussian((1.0, 1.0)), "replicate")
    Δχ² .-= minimum(Δχ²)
    x, y, Δχ² = let
        _x = logrange(extrema(1 ./ x)..., length = 500)
        _y = range(extrema(y)..., length = 500)
        _Δχ² = linear_interp((log10.(1 ./ αs), δs), Δχ², Iterators.product(log10.(_x), _y) |> collect)
        _x, _y, _Δχ²
    end
    # Δχ² = mapwindow(median, Δχ², (25, 25))
    hm = heatmap!(ax, x, y, Δχ²; rasterize = true, colormap = cmap, colorrange = (0, 10), highclip = last(Makie.to_colormap(cgrad(:lajolla; rev = true))))

    colorbar && Colorbar(g[1, 2], hm; label = L"\Delta \chi^2", labelsize = 11, ticklabelsize = 9, ticks = ([0, levels[1], 5, levels[2], 10], ["0", "1σ", "5", "2σ", "10"]))
    contour!(ax, x, y, Δχ²; levels = levels, labels = level_labels, labelformatter = (l) -> levelnames[argmin(abs.(levels .- l))], color = levelcolors)

    x, y, lps = extract(results[2])
    Δχ² = -2 .* (lps .- maximum(lps))
    Δχ² = imfilter(Δχ², Kernel.gaussian((1.0, 1.0)), "replicate")
    Δχ² .-= minimum(Δχ²)
    x, y, Δχ² = let
        _x = logrange(extrema(1 ./ x)..., length = 500)
        _y = range(extrema(y)..., length = 500)
        _Δχ² = linear_interp((log10.(1 ./ αs), δs), Δχ², Iterators.product(log10.(_x), _y) |> collect)
        _x, _y, _Δχ²
    end
    # Δχ² = mapwindow(median, Δχ², (25, 25))
    contour!(ax, x, y, Δχ²; levels = levels, color = levelcolors, linestyle = :dash)

    showΛCDM && hlines!(ax, [1]; color = limitcolors.λcdm, linewidth = 2)
    showΛCDM && ylims!(ax, (1.005, minimum(δs)))
    truth = !isnothing(m) && scatter!(ax, 1 / m.α, m.δ; color = :red, markersize = 8, marker = :star5, strokecolor = :black, strokewidth = 0.5, label = "Mock truth")
    legend && axislegend(ax; position = :lt, padding = (2, 8, 2, 2))
    return (ax, axtop, hm, truth)
end

foreach(results_αδ, scenarios) do results, (scenario, _)
    foreach(results, models) do results, m
        f = Figure(size = (300, 250); fontsize = 11)
        plot_αδ!(f[1, 1], results, m)
        save("$resultdir/08-dm-mock-scan-αδ=$(m.δ)-$(scenario).pdf", f; backend = CairoMakie, pt_per_unit = 1.0)
        display(f)
    end
end

# %%

function plot_βγ!(pos, results, m = nothing; colorbar = true, legend = true, level_labels = true, showlimits = false)
    g = GridLayout(pos)
    ax = Makie.Axis(
        g[1, 1];
        ylabel = L"\gamma", xlabel = L"\beta",
        limits = ((-0.13, maximum(βs)), (minimum(γs), 0.13)),
        aspect = AxisAspect(1)
    )

    cmap = cgrad(:lajolla; rev = true)
    x, y, lps = extract(results[1])
    Δχ² = -2 .* (lps .- maximum(lps))
    Δχ² = imfilter(Δχ², Kernel.gaussian((1.0, 1.0)), "replicate")
    Δχ² .-= minimum(Δχ²)
    x, y, Δχ² = let
        _x = range(extrema(x)..., length = 500)
        _y = range(extrema(y)..., length = 500)
        _Δχ² = linear_interp((x, y), Δχ², Iterators.product(_x, _y) |> collect)
        _x, _y, _Δχ²
    end
    # Δχ² = mapwindow(median, Δχ², (15, 15))
    hm = heatmap!(ax, x, y, Δχ²; rasterize = true, colormap = cmap, colorrange = (0.0, 20), highclip = last(Makie.to_colormap(cgrad(:lajolla; rev = true))))
    contour!(ax, x, y, Δχ²; levels = levels, labels = level_labels, labelformatter = (l) -> levelnames[argmin(abs.(levels .- l))], color = levelcolors)
    colorbar && Colorbar(g[1, 2], hm; label = L"\Delta \chi^2", labelsize = 11, ticklabelsize = 9)

    x, y, lps = extract(results[2])
    Δχ² = -2 .* (lps .- maximum(lps))
    Δχ² = imfilter(Δχ², Kernel.gaussian((1.0, 1.0)), "replicate")
    Δχ² .-= minimum(Δχ²)
    x, y, Δχ² = let
        _x = range(extrema(x)..., length = 500)
        _y = range(extrema(y)..., length = 500)
        _Δχ² = linear_interp((x, y), Δχ², Iterators.product(_x, _y) |> collect)
        _x, _y, _Δχ²
    end
    # Δχ² = mapwindow(median, Δχ², (15, 15))
    contour!(ax, x, y, Δχ²; levels = levels, color = levelcolors, linestyle = :dash)

    line_c, line_λ = if showlimits
        vlines!(ax, [0]; color = limitcolors.constant, linewidth = 2),
            hlines!(ax, [0]; color = limitcolors.λcdm, linewidth = 2)
    else
        nothing, nothing
    end

    truth = isnothing(m) ? nothing : scatter!(ax, m.β, m.γ; color = :red, markersize = 8, marker = :star5, strokecolor = :black, strokewidth = 0.5, label = "Mock truth")
    legend && axislegend(ax; position = :rt, padding = (2, 8, 2, 2))
    legend && showlimits && Legend(g[2, 1], [line_c, line_λ], ["Constant suppression", L"\Lambda\text{CDM}"]; orientation = :horizontal)
    return (ax, hm, line_c, line_λ, truth)
end

foreach(results_βγ, scenarios) do results, (scenario, _)
    foreach(results, models) do result, model
        f = Figure(size = (300, 220); fontsize = 11)
        plot_βγ!(f[1, 1], result, model)
        save("$resultdir/08-dm-mock-scan-βγ-δ=$(model.δ)-$scenario.pdf", f; backend = CairoMakie, pt_per_unit = 1.0)
        display(f)
    end
end

# %%
foreach(enumerate(models)) do (j, model)
    f = Figure(size = (440, 400); fontsize = 11)
    panels_αδ = [plot_αδ!(f[i, 1], result[j], model; colorbar = false, legend = false, showΛCDM = true, level_labels = false) for (i, result) in enumerate(results_αδ)]
    hidexdecorations!(panels_αδ[2][2])
    hidexdecorations!(panels_αδ[1][1], ticks = false, minorticks = false, ticklabels = false)
    linkaxes!(panels_αδ[1][1], panels_αδ[2][1])
    panels_βγ = [plot_βγ!(f[i, 2], result[j], model; colorbar = false, legend = false, level_labels = false, showlimits = true) for (i, result) in enumerate(results_βγ) ]
    linkaxes!(panels_βγ[1][1], panels_βγ[2][1])
    hidexdecorations!(panels_βγ[1][1], ticks = false, minorticks = false, ticklabels = false)
    foreach(((i, (scenario, _)),) -> Label(f[i, 0], text = titlecase("$scenario"), font = :bold, tellheight = false, rotation = π / 2), enumerate(scenarios))
    Colorbar(f[1:2, 3], panels_αδ[1][3]; label = L"\Delta \chi^2", labelsize = 11, ticklabelsize = 9, ticks = ([0, levels[1], 5, levels[2], 10], ["0", rich("1𝜎"; color = levelcolors[1], font = :bold), "5", rich("2𝜎"; color = levelcolors[2], font = :bold), "10"]))
    dash_entry = [
        LineElement(color = levelcolors[1], linestyle = :dash, points = Point2f[(0, 0.65), (1, 0.65)]),
        LineElement(color = levelcolors[2], linestyle = :dash, points = Point2f[(0, 0.35), (1, 0.35)]),
    ]
    Legend(
        f[3, 1:2],
        [[panels_αδ[1][4], panels_βγ[1][3:4]...], [LineElement.(color = levelcolors[1]), LineElement(color = levelcolors[2]), dash_entry]],
        [["Mock truth", "Constant suppression", L"\Lambda\text{CDM}"], [L"1\sigma", L"2\sigma", L"%$forecast_factor \times 𝚺_\mathrm{DESI}"]],
        [nothing, nothing];
        orientation = :vertical, nbanks = 3, tellheight = true, patchsize = (25, 14),
        padding = (0, 0, 0, 0), margin = (0, 0, 0, 0), framevisible = false
    )
    rowgap!(f.layout, 5)
    colgap!(f.layout, 5)
    colgap!(f.layout, 2, 20)
    save("$resultdir/08-dm-mock-scan-combined-δ=$(model.δ).pdf", f; backend = CairoMakie, pt_per_unit = 1.0)
    f
end

# %%
# foreach(enumerate(results_desi_αδ)) do (i, results)
#     f = Figure(size = (300, 250); fontsize = 11)
#     plot_αδ!(f[1, 1], results; legend = false)
#     save("$resultdir/08-dm-desi-scan-αδ-model-$i.pdf", f; backend = CairoMakie, pt_per_unit = 1.0)
#     display(f)
# end
