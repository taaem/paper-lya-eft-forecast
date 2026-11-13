# %% Setup
@info "Running generation of mock data for the baseline analysis..."
include("00-setup.jl")

# %% Setup the mocks
@info "Generating the mock..."

# This interpolates the best-fit DESI values from
# arXiv:2601.21432 [astro-ph.CO]
# to the middle of the redshift range defined by z
z_0, z_1 = 2.2, 4.2
z_avg = mean(zs)
function interpolate_hcd_param(f_0, f_1, z)
    t = (z - z_0) / (z_1 - z_0)
    return exp(log(f_0) + t * (log(f_1) - log(f_0)))  # log-linear
end

const HCD_BESTFIT = (;
    f_HCD_LLS = interpolate_hcd_param(0.246, 0.218, z_avg),
    f_HCD_subDLA = interpolate_hcd_param(1.69e-4, 0.026, z_avg),
    f_HCD_smallDLA = interpolate_hcd_param(0.0057, 0.0043, z_avg),
    f_HCD_largeDLA = interpolate_hcd_param(0.0091, 0.0096, z_avg),
)

const METALS_BESTFIT = (;
    f_SiIII = interpolate_hcd_param(0.0152, 0.0183, z_avg),
    k_SiIII = interpolate_hcd_param(0.00744, 0.0076, z_avg),
    f_SiII = interpolate_hcd_param(0.0252, 0.0076, z_avg),
    k_SiII = interpolate_hcd_param(0.0035, 0.0156, z_avg),
    f_SiII_SiII = interpolate_hcd_param(1.49, 2.65, z_avg),
    k_SiII_SiII = interpolate_hcd_param(0.0121, 0.0046, z_avg),
    r_SiIIa = interpolate_hcd_param(2.29, 1.82, z_avg),
    r_SiII_SiIII = interpolate_hcd_param(1.81, 28, z_avg),
)

# Helper to save the mock in the format that can easily be read again with the load_data() function
function save_mock(filename, data::LymanDataModel, input::LymanFluxInput)
    df = DataFrame(z = Float64[], P = Float64[], k = Float64[], σ = Float64[])
    for (i, z) in enumerate(data.zs)
        for j in eachindex(data.flux𝐏[i])
            push!(df, [z, data.flux𝐏[i][j], data.qs[i][j], data.σ[i][j]])
        end
    end

    return jldsave("$datadir/MOCK/$filename.jld2"; zs = data.zs, input, df = df, cov = Matrix(data.Σ), meanflux = data.F̄s)
end

# %% Setup truth
# Sherwood/DESI based: β and ct from a Sherwood fit (z = 2.6-3.6, q_max = 0.06, no contaminants) with ct fixed to (α_ct, γ_ct) = (-4, -6);
# F from a DESI refit with these β, ct and the Chaves-Montero contaminants fixed.
# Note: γ_ct is only mildly constrained. Sherwood prefers steeper values (free fit: -13), while DESI is consistent with any value.
bias_nt = (; α_β = -1.6, γ_β = -1.95, α_F = 0.05775, γ_F = 6.36, α_ct = -4.0, γ_ct = -6.0)
metals_nt = METALS_BESTFIT
hcd_nt = HCD_BESTFIT

bias = LymanBiasParameters(; bias_nt...)
metals = MetalContaminants(; metals_nt...)
hcds = HCDContaminants(; LLS = hcd_nt[:f_HCD_LLS], subDLA = hcd_nt[:f_HCD_subDLA], smallDLA = hcd_nt[:f_HCD_smallDLA], largeDLA = hcd_nt[:f_HCD_largeDLA])

# Load DESI for the covariance, load full file
zs_full = [2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.2]
growths_full = CLASS.growth_CLASS(zs_full, cl = cl)
Hs_full = CLASS.H_CLASS(zs_full, cl = cl)
lrm_full = LymanRedshiftMapping(zs_full, Hs_full, growths_full, h)
data_desi = load_data(:DESI, zs_full, datadir = datadir, k_cuts = (q_min, Inf))

# Calculate the mock prediction
ps1d_raw_full = model_1D𝐏(model_lin𝐏(pslin), lrm_full)();
lyman_input = LymanFluxInput(ps1d_raw_full, bias, metals, hcds)
ps1d_mock_full = flux𝐏(data_desi, lyman_input)

# Build data tuple using the DESI covariance
data_mock_full = LymanDataModel(data_desi; flux𝐏 = ps1d_mock_full)

@info "Saving mock data..."
save_mock("mock_lcdm", data_mock_full, lyman_input)
# %% Load mock with restricted length
data_mock, fluxinput = load_data(:MOCK, zs; datadir, k_cuts = (q_min, q_max));

# %% Calculate illustrative fits for the plot
@info "Calculating illustrative fits for the plot..."
qs = [logrange(extrema(data_mock.qs[i])..., 1000) for i in eachindex(zs)]
# EFT-only
ps1d_eft = let
    m = model_flux𝐏(data_mock, model_1D𝐏 = model_1D𝐏(fluxinput.𝐏s), model_metals = model_metals_off(), model_hcds = model_hcds_off())
    _mle = maximum_likelihood(m, LBFGS(); initial_params = InitFromParams(generate_model_params(bias)), maxiters = 20_000)

    save_mode_diagnostic("02-eft-only-best-fit.txt", m, _mle, data_mock; description = "Best fit summary for EFT only")

    flux𝐏(data_mock, (m | _mle.params)(); qs = qs)
end
# Full model
ps1d_full = let
    m = model_flux𝐏(data_mock; model_1D𝐏 = model_1D𝐏(fluxinput.𝐏s))
    _mle = maximum_likelihood(m, LBFGS(); initial_params = InitFromParams(generate_model_params(fluxinput)))

    save_mode_diagnostic("02-full-best-fit.txt", m, _mle, data_mock; description = "Best fit summary for the full model")

    flux𝐏(data_mock, (m | _mle.params)(); qs = qs)
end


# %% Plot of the mock 1D power spectrum
@info "Create various plots..."
let
    f = Figure(size = 0.9 .* (440, 250); fontsize = 11, palette = (color = cgrad(:batlow, length(zs); categorical = true),), linewidth = 1.0)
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
        # First plot
        lines!(
            ax1,
            qs[i_z],
            qs[i_z] .* ps1d_full[i_z] / π;
            color = Cycled(i_z),
        )
        lines!(
            ax1,
            qs[i_z],
            qs[i_z] .* ps1d_eft[i_z] / π;
            color = Cycled(i_z),
            linestyle = :dot
        )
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
        [
            [MarkerElement(marker = :circle, color = Cycled(i_z), strokecolor = :black, strokewidth = 0.5) for (i_z, z) in Iterators.reverse(enumerate(zs))]...,
            LineElement(), LineElement(linestyle = :dot),
        ],
        [[L"z = %$(string(z))" for z in reverse(zs)]..., "Full model", "EFT only"];
        # ["Redshifts", "Lines"];
        rowgap = 0, nbanks = 2, position = :lt, titlesize = 9, labelsize = 9, orientation = :horizontal
    )
    # colgap!(f.layout, 5)

    save("$resultdir/02-mock-ps1d.pdf", f; backend = CairoMakie, pt_per_unit = 1.0)
    f
end

# Full mock
let
    qsplot = [logrange(extrema(data_mock_full.qs[i])..., 1000) for i in eachindex(zs_full)]
    ps1d_plot = flux𝐏(data_mock_full, lyman_input; qs = qsplot)

    f = Figure(size = 0.9 .* (440, 250); fontsize = 11, palette = (color = cgrad(:batlow, length(zs_full); categorical = true),), linewidth = 1.0)
    ax1 = Makie.Axis(
        f[1, 1];
        yscale = log10,
        xlabel = L"k \quad \left[\mathrm{s}\,\mathrm{km}^{-1}\right]",
        ylabel = L"k \; P_\mathrm{1D}(k) / \pi",
        limits = ((0.0, 0.045), (8.0e-3, 2.0e0)),
        yticks = LogTicks(-3:1),
        yminorticksvisible = true, yminorgridvisible = true,
        yminorticks = IntervalsBetween(9),
    )

    map(Iterators.reverse(enumerate(zs_full))) do (i_z, z)
        lines!(
            ax1,
            qsplot[i_z],
            qsplot[i_z] .* ps1d_plot[i_z] / π;
            color = Cycled(i_z),
            linestyle = :solid
        )
        errorbars!(
            ax1,
            data_mock_full.qs[i_z],
            data_mock_full.qs[i_z] .* data_mock_full.flux𝐏[i_z] / π,
            data_mock_full.qs[i_z] .* data_mock_full.σ[i_z] / π,
            whiskerwidth = 3,
            linewidth = 0.2,
            color = :black
        )
        scatter!(
            ax1,
            data_mock_full.qs[i_z],
            data_mock_full.qs[i_z] .* data_mock_full.flux𝐏[i_z] / π,
            color = Cycled(i_z),
            strokecolor = :black,
            strokewidth = 0.2,
            markersize = 3,
        )
    end

    axislegend(
        ax1,
        [MarkerElement(marker = :circle, color = Cycled(i_z), strokecolor = :black, strokewidth = 0.4, markersize = 6) for (i_z, z) in Iterators.reverse(enumerate(zs_full))],
        [L"z = %$(string(z))" for z in reverse(zs_full)];
        rowgap = 0, nbanks = 2, position = :lt, labelsize = 7, orientation = :horizontal, patchlabelgap = 0
    )
    # colgap!(f.layout, 5)

    save("$resultdir/02-mock-ps1d-fr.pdf", f; backend = CairoMakie, pt_per_unit = 1.0)
    f
end

# %% Diagnostic plots of the contaminants
let
    i_z1 = 1 # z = 2.6
    i_z2 = 6 # z = 3.6
    i_zs = [i_z1, i_z2]
    colors = cgrad(:batlow, length(zs); categorical = true)
    c3 = :black

    qs = range(0.001, 0.04, length = 1000)


    f = Figure(size = (440, 500); fontsize = 9)

    ax1 = Makie.Axis(f[1, 1]; title = L"C_\text{Lyα‐SiIII}")
    for i in i_zs
        lines!(
            ax1, qs, first.(MetalContaminants(; f_SiIII = metals_nt.f_SiIII, k_SiIII = metals_nt.k_SiIII).(qs, data_mock.F̄s[i]));
            label = L"z = %$(zs[i])", color = colors[i]
        )
    end
    vlines!(ax1, metals_nt.k_SiIII; linewidth = 1, linestyle = :dot, color = c3)
    axislegend(ax1, [LineElement(color = c3, linestyle = :dot, linewidth = 1)], [L"k_{\text{SiIII}}"]; padding = (3, 3, 0, 0))

    ax2 = Makie.Axis(f[1, 2]; title = L"C_\text{Lyα‐SiII}")
    for i in i_zs
        lines!(
            ax2, qs, first.(MetalContaminants(; f_SiII = metals_nt.f_SiII, k_SiII = metals_nt.k_SiII, r_SiIIa = metals_nt.r_SiIIa).(qs, data_mock.F̄s[i]));
            label = L"z = %$(zs[i])", color = colors[i]
        )
    end
    vlines!(ax2, metals_nt.k_SiII; linewidth = 1, linestyle = :dot, color = c3)
    axislegend(ax2, [LineElement(color = c3, linestyle = :dot, linewidth = 1)], [L"k_{\text{SiII}}"]; padding = (3, 3, 0, 0))
    linkyaxes!(ax1, ax2)

    ax3 = Makie.Axis(f[2, 1]; title = L"C_\text{SiII‐SiIII}")
    ylims!(ax3, 0.89, 1.11)

    for i in i_zs
        lines!(
            ax3, qs,
            1.0 .+ first.(MetalContaminants(; f_SiIII = metals_nt.f_SiIII, f_SiII = metals_nt.f_SiII, r_SiIIa = metals_nt.r_SiIIa, r_SiII_SiIII = metals_nt.r_SiII_SiIII).(qs, data_mock.F̄s[i]))
                .- first.(MetalContaminants(; f_SiIII = metals_nt.f_SiIII, f_SiII = metals_nt.f_SiII, r_SiIIa = metals_nt.r_SiIIa).(qs, data_mock.F̄s[i]));
            label = L"z = %$(zs[i])", color = colors[i]
        )
    end
    linkxaxes!(ax1, ax3)

    ax4 = Makie.Axis(f[2, 2]; title = L"C_\text{SiII‐SiII}\text{ (additive)}", ylabel = L"\left[\mathrm{km}\,\mathrm{s}^{-1}\right]")

    for i in i_zs
        lines!(
            ax4, qs, last.(MetalContaminants(; f_SiII_SiII = metals_nt.f_SiII_SiII, k_SiII_SiII = metals_nt.k_SiII_SiII).(qs, data_mock.F̄s[i])), label = L"z = %$(zs[i])", color = colors[i]
        )
    end
    vlines!(ax4, metals_nt.k_SiII_SiII; linewidth = 1, linestyle = :dot, color = c3)
    axislegend(ax4, [LineElement(color = c3, linestyle = :dot, linewidth = 1)], [L"k_{\text{SiII‐SiII}}"]; padding = (3, 3, 0, 0))
    linkxaxes!(ax2, ax4)

    ax5 = Makie.Axis(f[3, 1:2]; title = L"C_\text{HCD}")
    hcd_absorbers = LoopsInTheForest.hcd_absorbers.(zs, Ref(fluxinput.hcds))
    for i in i_zs
        lines!(
            ax5, qs, broadcast(q -> (1 + sum(a -> a(q), hcd_absorbers[i])), qs), label = L"z = %$(zs[i])", color = colors[i]
        )
    end

    linestyles = [:dot, :dash, :dashdot, :dashdotdot]
    for (i, a) in enumerate(hcd_absorbers[i_z1])
        lines!(
            ax5, qs, 1 .+ a.(qs), color = colors[i_z1], alpha = 0.5, linestyle = linestyles[i], linewidth = 1
        )
    end

    axislegend(
        ax5,
        [LineElement(color = colors[i_z1], alpha = 0.5, linestyle = linestyles[i], linewidth = 1) for i in 1:length(hcd_absorbers[i_z1])],
        [string.(propertynames(fluxinput.hcds))...];
        padding = (3, 3, 0, 0), rowgap = 0
    )
    f

    Label(f[1:2, 0], text = "Metal contaminations", fontsize = 11, rotation = pi / 2)
    Label(f[3, 0], text = "HCD contamination", fontsize = 11, rotation = pi / 2)
    Label(f[end + 1, 1:end], text = L"k \quad \left[\mathrm{s}\,\mathrm{km}^{-1}\right]", fontsize = 11)
    Legend(
        f[end + 1, 1:end],
        [ax1, ax2, ax3, ax4, ax5];
        orientation = :horizontal, tellheight = true, frame = false, merge = true
    )

    save("$resultdir/02-contaminations.pdf", f; backend = CairoMakie, pt_per_unit = 1.0)
end

# %% Baseline correlation matrix
@info "Computing Fisher matrix for baseline analysis..."
m_mock = model_flux𝐏(data_mock; model_1D𝐏 = model_1D𝐏(fluxinput.𝐏s))
params_nt = generate_model_params(fluxinput)

F_mock = fishermatrix(m_mock, params_nt)
@info "Plotting correlation matrix and PCA..."
plot_corr_and_pca(joinpath(resultdir, "02-mock"), F_mock)
