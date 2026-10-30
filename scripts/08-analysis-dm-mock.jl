# %%
include("00-setup.jl")

# %%
_, fluxinput_ref = load_data(:MOCK, zs, datadir = datadir; k_cuts = (q_min, q_max))
data_desi = load_data(:DESI, zs, datadir = datadir, k_cuts = (q_min, q_max))

# %%
α, β, γ, δ = 1 / 5, β_wdm, γ_wdm, 0.8
ps1d_raw = (model_1D𝐏(model_lin𝐏_αβγδ(pslin), lrm) | (; α, β, γ, δ))()
fluxinput = LymanFluxInput(
    ps1d_raw,
    LymanBiasParameters(;
        α_β = fluxinput_ref.bias.β.α, γ_β = fluxinput_ref.bias.β.γ,
        α_F = 1.8 * fluxinput_ref.bias.F.α, γ_F = fluxinput_ref.bias.F.γ,
        α_ct = fluxinput_ref.bias.ct.α, γ_ct = fluxinput_ref.bias.ct.γ,
    ),
    fluxinput_ref.metals, fluxinput_ref.hcds
)
# Build data tuple using the DESI covariance
data_mock = LymanDataModel(data_desi; flux𝐏 = flux𝐏(data_desi, fluxinput))

# %%
let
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
            data_mock.qs[i_z],
            data_mock.qs[i_z] .* data_mock.flux𝐏[i_z] / π,
            data_mock.qs[i_z] .* data_mock.σ[i_z] / π,
            whiskerwidth = 3,
            linewidth = 0.2,
            color = :black
        )
        scatter!(
            ax1,
            data_mock.qs[i_z],
            data_mock.qs[i_z] .* data_mock.flux𝐏[i_z] / π,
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

    save("$resultdir/08-mock-ps1d.pdf", f; backend = CairoMakie, pt_per_unit = 1.0)
    f
end

# %%
αs = 1 ./ logrange(1.0e0, 1.0e1; length = 30)
δs = range(δ - 0.2, 1.0; length = 30)
# νs = range(0.5, 1.5; length = 10)
parametergrid = [(; α, δ) for α in αs, δ in δs]

gs = GridScan(parametergrid)
gs_truth = GridScan([(; α, δ) for α in [α], δ in [δ]])

# %%
# @model function model_lin𝐏_ανδ(lin𝐏)
#     α ~ LogUniform(0.09, 10.1)
#     ν ~ Uniform(0.1, 5.0)
#     δ ~ Uniform(0.0, 1.0)

#     ks = logrange(minimum(lin𝐏.x), maximum(lin𝐏.x), 1000)
#     lin𝐏_mod = LogLogInterpolation(ks, lin𝐏_αβγδ.(Ref(lin𝐏), ks, α, 2 * ν, -5 / ν, δ); extrap = Extrap(:extend))

#     return lin𝐏_mod
# end
m = model_lin𝐏_αβγδ(pslin) | (; β, γ)

# %%
results = gs(data_mock, m; model_1D𝐏_args = (lrm,), prior = prior_from_scenario(:moderate, generate_model_params(fluxinput)), initial_params = generate_model_params(fluxinput), maxiters = 20_000)
results_truth = gs_truth(data_mock, m; model_1D𝐏_args = (lrm,), prior = prior_from_scenario(:moderate, generate_model_params(fluxinput)), initial_params = generate_model_params(fluxinput), maxiters = 20_000)

# %%
@info "Saving results to $(joinpath(resultdir, "08-dm-mock-scan.jld2"))..."
@save joinpath(resultdir, "08-dm-mock-scan.jld2") results = LoopsInTheForest.slim.(results) parametergrid gs

# %%
let
    f = Figure(size = (300, 250); fontsize = 11)
    ax = Makie.Axis(
        f[1, 1];
        ylabel = L"\delta", xlabel = L"k_\text{step}\quad\left[h\;\mathrm{Mpc}^{-1}\right]", #xlabel = L"\alpha \quad \left[\mathrm{Mpc}\;h^{-1}\right]",
        xscale = log10, xticks = LogTicks(-2:2), xminorticksvisible = true, xminorticks = IntervalsBetween(9),
        yreversed = true,
        limits = (extrema(1 ./ αs), (0.6, 1.0)),
    )

    axtop = Makie.Axis(
        f[1, 1];
        xaxisposition = :top, xscale = log10,
        xlabel = L"\alpha \quad \left[\mathrm{Mpc}\;h^{-1}\right]",
        xticks = LogTicks(-2:1), xgridvisible = false, xminorticksvisible = true, xminorticks = IntervalsBetween(9), xreversed = true
    )
    hidespines!(axtop)
    hideydecorations!(axtop)
    xlims!(axtop, extrema(αs))

    cmap = cgrad(:lajolla; rev = true)
    x, y, lps = extract(results)
    Δχ² = -2 .* (lps .- maximum(extract(results_truth)[3]))
    hm = heatmap!(ax, 1 ./ αs, y, Δχ²; colormap = cmap, colorrange = (0.0, 20), highclip = last(Makie.to_colormap(cgrad(:lajolla; rev = true))))
    Colorbar(f[1, 2], hm; label = L"\Delta \chi^2", labelsize = 11, ticklabelsize = 9)
    scatter!(ax, 1 / α, δ; color = :red, markersize = 8, marker = :star5, strokecolor = :black, strokewidth = 0.5, label = "Mock truth")

    levels = [quantile(Chisq(2), 0.6827), quantile(Chisq(2), 0.95)] # Update these values again
    names = ["1σ", "2σ"]
    contour!(ax, 1 ./ αs, y, Δχ²; levels = reverse(levels), labels = true, labelformatter = (l) -> names[argmin(abs.(levels .- l))], color = [:indigo, :teal])
    axislegend(ax; position = :lt, padding = (2, 8, 2, 2))
    save("$resultdir/08-dm-mock-scan.pdf", f; backend = CairoMakie, pt_per_unit = 1.0)
    f
end
