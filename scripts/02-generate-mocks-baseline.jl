# %% Setup
include("00-setup.jl")

# %% Setup the mocks
@info "Calculating the ΛCDM mock..."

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
function save_mock(filename, data, params, params_bias, params_metals, params_hcd)
    df = DataFrame(z = Float64[], P = Float64[], k = Float64[], σ = Float64[])
    for (i, z) in enumerate(data.zs)
        for j in eachindex(data.P[i])
            push!(df, [z, data.P[i][j], data.qs[i][j], data.σ[i][j]])
        end
    end

    return jldsave("$datadir/MOCK/$filename.jld2"; zs, params, params_bias, params_metals, params_hcd, df = df, cov = Matrix(data.Σ))
end

# %% Setup truth
# Sherwood/DESI based
bias_nt = (; α_β = -2.0, γ_β = -1.7, α_F = 0.022, γ_F = 6.0, α_ct = 25, γ_ct = 5.0)
metals_nt = METALS_BESTFIT
hcd_nt = HCD_BESTFIT
nuissance_log_nt = to_log_params(merge(metals_nt, hcd_nt))

nuissance = LyαTopEFT.NuissanceParameters(; metals_nt..., hcd_nt...)
bias = LyαTopEFT.BiasParameters(; bias_nt...)

# Load DESI for the covariance, load full file
zs_full = [2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.2]
D₊s_full = CLASS.growth_CLASS(zs_full, cl = cl)
velocity_conversion_full = CLASS.get_velocity_conversion(zs_full, cl = cl)
data_desi = load_data(:DESI, zs_full, datadir = datadir, k_cuts = (q_min, Inf))
F_bar_full = F_bar_desi[in.(F_bar_desi.z, Ref(zs_full)), :F_bar]

# Calculate the mock prediction
ps1d_raw_full = LyαTopEFT.solve_oneloop_and_project(pslin, D₊s_full, velocity_conversion_full, zs_full);
ps1d_mock_full = LyαTopEFT.ps1d_eft(Float64, data_desi.qs, zs_full, ps1d_raw_full; bias_params = bias, nuissance_params = nuissance, F_bar = F_bar_full)

# Build data tuple using the DESI covariance
data_mock_full = (; zs = zs_full, qs = data_desi.qs, P = ps1d_mock_full, P_vec = vecflattened(ps1d_mock_full), σ = data_desi.σ, Σ = data_desi.Σ)

save_mock("mock_lcdm", data_mock_full, nothing, bias_nt, metals_nt, hcd_nt)
@info "Mock data saved"
# %% Load mock with restricted length
data_mock, _, _, _, _ = load_data(:MOCK, zs; datadir, k_cuts = (q_min, q_max));

# %% Calculate illustrative fits for the plot
qs = [logrange(extrema(data_mock.qs[i])..., 1000) for i in eachindex(zs)]
ps1d_raw = LyαTopEFT.solve_oneloop_and_project(pslin, D₊s, velocity_conversion, zs);
# EFT-only
ps1d_eft = let
    _mle = maximum_likelihood(
        LyαTopEFT.model_1d(ps1d_raw, data_mock; fit_LyaSiIII = false, fit_LyaSiII = false, fit_SiII_SiII = false, fit_hcd = false, F_bar = F_bar),
        LBFGS();
        initial_params = InitFromParams((; bias = bias_nt)), maxiters = 20_000
    )

    save_mode_diagnostic(
        "02-eft-only-best-fit.txt", _mle, ps1d_raw, data_mock;
        description = "Best fit summary for EFT only", include_nuissance = false, F_bar = F_bar
    )

    LyαTopEFT.ps1d_eft(
        Float64, qs, zs, ps1d_raw; F_bar = F_bar,
        bias_params = LyαTopEFT.BiasParameters(NamedTuple(_mle.params[@varname(bias)]))
    )
end
# Full model
ps1d_full = let
    _mle = maximum_likelihood(
        LyαTopEFT.model_1d(ps1d_raw, data_mock; F_bar = F_bar),
        LBFGS();
        initial_params = InitFromParams((; bias = bias_nt, nuissance = nuissance_log_nt))
    )

    save_mode_diagnostic(
        "02-full-best-fit.txt", _mle, ps1d_raw, data_mock;
        description = "Best fit summary for the full model", include_nuissance = true, F_bar = F_bar
    )

    LyαTopEFT.ps1d_eft(
        Float64, qs, zs, ps1d_raw; F_bar = F_bar,
        bias_params = LyαTopEFT.BiasParameters(NamedTuple(_mle.params[@varname(bias)])),
        nuissance_params = LyαTopEFT.NuissanceParameters(NamedTuple(_mle.params[@varname(nuissance)])),
    )
end

# # EFT-only (suppression model)
# α = 1.0
# δ = 0.7
# pslin_mod = LogSpline(LyαTopEFT.pslin_αβγδ.(Ref(pslin), kslin, α, β, γ, δ), kslin; extrapolation = ExtrapolationType.Extension)
# ps1d_mod_raw = LyαTopEFT.solve_oneloop_and_project(pslin_mod, D₊s, velocity_conversion, zs)
# ps1d_eft_αδ = let
#     _mle = maximum_likelihood(
#         LyαTopEFT.model_1d(ps1d_mod_raw, data_mock; fit_LyaSiIII = false, fit_LyaSiII = false, fit_SiII_SiII = false, fit_hcd = false, F_bar = F_bar),
#         LBFGS();
#         initial_params = InitFromParams((; bias = bias_nt))
#     )

#     save_mode_diagnostic(
#         "02-eft-suppression-best-fit.txt", _mle, ps1d_mod_raw, data_mock;
#         description = "Best fit summary for EFT only with α = $α and δ = $δ", include_nuissance = false, F_bar = F_bar
#     )

#     LyαTopEFT.ps1d_eft(
#         Float64, qs, zs, ps1d_mod_raw; F_bar = F_bar,
#         bias_params = LyαTopEFT.BiasParameters((NamedTuple(_mle.params[@varname(bias)])...))
#     )
# end
# # Full model (suppression model)
# ps1d_full_αδ = let
#     _mle = maximum_likelihood(
#         LyαTopEFT.model_1d(ps1d_mod_raw, data_mock; F_bar = F_bar),
#         LBFGS();
#         initial_params = InitFromParams((; bias = bias_nt, nuissance = merge(metals_nt, hcd_nt)))
#     )

#     save_mode_diagnostic(
#         "02-full-suppression-best-fit.txt", _mle, ps1d_mod_raw, data_mock;
#         description = "Best fit summary for the full model with α = $α and δ = $δ", include_nuissance = true, F_bar = F_bar
#     )

#     LyαTopEFT.ps1d_eft(
#         Float64, qs, zs, ps1d_mod_raw; F_bar = F_bar,
#         bias_params = LyαTopEFT.BiasParameters((NamedTuple(_mle.params[@varname(bias)])...)),
#         nuissance_params = LyαTopEFT.NuissanceParameters((NamedTuple(_mle.params[@varname(nuissance)])...)),
#     )
# end

# %% Plot of the mock 1D power spectrum
@info "Generating plots..."
let
    f = Figure(size = (440, 250); fontsize = 11, palette = (color = cgrad(:batlow, length(zs); categorical = true),), linewidth = 1.0)
    ax1 = Makie.Axis(
        f[1, 1];
        yscale = log10,
        xlabel = L"k \quad \left[\mathrm{s}\,\mathrm{km}^{-1}\right]",
        ylabel = L"k \; P_{\mathrm{1D}}(k)",
        limits = ((0.0, 0.03), (3.0e-2, 1.0e0)),
        yticks = [1.0e-2, 1.0e-1, 1.0e0],
        yminorticksvisible = true, yminorgridvisible = true,
        yminorticks = IntervalsBetween(9),
    )

    map(Iterators.reverse(enumerate(zs))) do (i_z, z)
        # First plot
        lines!(
            ax1,
            qs[i_z],
            qs[i_z] .* ps1d_full[i_z];
            color = Cycled(i_z),
        )
        lines!(
            ax1,
            qs[i_z],
            qs[i_z] .* ps1d_eft[i_z];
            color = Cycled(i_z),
            linestyle = :dot
        )
        # errorbars!(
        #     ax1,
        #     data_mock.qs[:, i_z],
        #     data_mock.qs[:, i_z] .* data_mock.P[:, i_z],
        #     data_mock.qs[:, i_z] .* data_mock.σ[:, i_z],
        #     whiskerwidth = 3,
        #     linewidth = 0.5,
        #     color = :black
        # )
        scatter!(
            ax1,
            data_mock.qs[i_z],
            data_mock.qs[i_z] .* data_mock.P[i_z],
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
        rowgap = 0, nbanks = 2, position = :rb, titlesize = 9, labelsize = 9, orientation = :horizontal
    )
    # colgap!(f.layout, 5)

    save("$resultdir/02-mock-ps1d.pdf", f; backend = CairoMakie, pt_per_unit = 1.0)
    f
end

# Full mock
let
    qsplot = [logrange(extrema(data_mock_full.qs[i])..., 1000) for i in eachindex(zs_full)]
    ps1d_plot = LyαTopEFT.ps1d_eft(Float64, qsplot, zs_full, ps1d_raw_full; bias_params = bias, nuissance_params = nuissance, F_bar = F_bar_full)
    f = Figure(size = (440, 250); fontsize = 11, palette = (color = cgrad(:batlow, length(zs_full); categorical = true),), linewidth = 1.0)
    ax1 = Makie.Axis(
        f[1, 1];
        yscale = log10,
        xlabel = L"k \quad \left[\mathrm{s}\,\mathrm{km}^{-1}\right]",
        ylabel = L"k \; P_{\mathrm{1D}}(k)",
        limits = ((0.0, 0.045), (1.0e-2, 1.0e0)),
        yticks = [1.0e-2, 1.0e-1, 1.0e0],
        yminorticksvisible = true, yminorgridvisible = true,
        yminorticks = IntervalsBetween(9),
    )

    map(Iterators.reverse(enumerate(zs_full))) do (i_z, z)
        lines!(
            ax1,
            qsplot[i_z],
            qsplot[i_z] .* ps1d_plot[i_z];
            color = Cycled(i_z),
            linestyle = :solid
        )
        scatter!(
            ax1,
            data_mock_full.qs[i_z],
            data_mock_full.qs[i_z] .* data_mock_full.P[i_z],
            color = Cycled(i_z),
            strokecolor = :black,
            strokewidth = 0.2,
            markersize = 3,
        )
    end

    axislegend(
        ax1,
        [MarkerElement(marker = :circle, color = Cycled(i_z), strokecolor = :black, strokewidth = 0.5) for (i_z, z) in Iterators.reverse(enumerate(zs_full))],
        [L"z = %$(string(z))" for z in reverse(zs_full)];
        # ["Redshifts", "Lines"];
        rowgap = 0, colgap = 3, nbanks = 2, position = :rb, titlesize = 9, labelsize = 9, orientation = :horizontal, gap = 0
    )
    # colgap!(f.layout, 5)

    save("$resultdir/02-mock-ps1d-fr.pdf", f; backend = CairoMakie, pt_per_unit = 1.0)
    f
end

# %% Diagnostic plots of the contaminants
let
    i_z1 = 1 # z = 2.6
    i_z2 = 6 # z = 3.6
    z1 = zs[i_z1]
    z2 = zs[i_z2]
    colors = cgrad(:batlow, length(zs); categorical = true)
    c1 = colors[i_z1]
    c2 = colors[i_z2]
    c3 = :black

    qs = range(0.001, 0.04, length = 1000)

    F_bar1 = F_bar_desi[F_bar_desi.z .== z1, :F_bar][1]
    F_bar2 = F_bar_desi[F_bar_desi.z .== z2, :F_bar][1]

    f = Figure(size = (440, 500); fontsize = 9)

    ax1 = Makie.Axis(f[1, 1]; title = L"C_\text{Lyα‐SiIII}")
    lines!(
        ax1, qs, first.(
            LyαTopEFT.metal_correction.(
                qs, z1; params = LyαTopEFT.NuissanceParameters{Float64}(;
                    f_SiIII = metals_nt.f_SiIII,
                    k_SiIII = metals_nt.k_SiIII
                ),
                F_bar = F_bar1
            )
        )[:, 1]; label = L"z = %$z1", color = c1
    )
    lines!(
        ax1, qs, first.(
            LyαTopEFT.metal_correction.(
                qs, z2; params = LyαTopEFT.NuissanceParameters{Float64}(;
                    f_SiIII = metals_nt.f_SiIII,
                    k_SiIII = metals_nt.k_SiIII
                ),
                F_bar = F_bar2
            )
        )[:, 1]; label = L"z = %$z2", color = c2
    )
    vlines!(ax1, metals_nt.k_SiIII; linewidth = 1, linestyle = :dot, color = c3)
    axislegend(ax1, [LineElement(color = c3, linestyle = :dot, linewidth = 1)], [L"k_{\text{SiIII}}"]; padding = (3, 3, 0, 0))

    ax2 = Makie.Axis(f[1, 2]; title = L"C_\text{Lyα‐SiII}")
    lines!(
        ax2, qs, first.(
            LyαTopEFT.metal_correction.(
                qs, z1; params = LyαTopEFT.NuissanceParameters{Float64}(;
                    f_SiIII = 0,
                    f_SiII = metals_nt.f_SiII,
                    k_SiII = metals_nt.k_SiII,
                    r_SiIIa = metals_nt.r_SiIIa,
                ),
                F_bar = F_bar1
            )
        )[:, 1]; label = L"z = %$z1", color = c1
    )
    lines!(
        ax2, qs, first.(
            LyαTopEFT.metal_correction.(
                qs, z2; params = LyαTopEFT.NuissanceParameters{Float64}(;
                    f_SiIII = 0,
                    f_SiII = metals_nt.f_SiII,
                    k_SiII = metals_nt.k_SiII,
                    r_SiIIa = metals_nt.r_SiIIa,
                ),
                F_bar = F_bar2
            )
        )[:, 1]; label = L"z = %$z2", color = c2
    )
    vlines!(ax2, metals_nt.k_SiII; linewidth = 1, linestyle = :dot, color = c3)
    axislegend(ax2, [LineElement(color = c3, linestyle = :dot, linewidth = 1)], [L"k_{\text{SiII}}"]; padding = (3, 3, 0, 0))
    linkyaxes!(ax1, ax2)

    ax3 = Makie.Axis(f[2, 1]; title = L"C_\text{SiII‐SiIII}")
    ylims!(ax3, 0.89, 1.11)
    lines!(
        ax3, qs, first.(
            LyαTopEFT.metal_correction.(
                qs, z1; params = LyαTopEFT.NuissanceParameters{Float64}(;
                    f_SiIII = metals_nt.f_SiIII,
                    f_SiII = metals_nt.f_SiII,
                    r_SiIIa = metals_nt.r_SiIIa,
                    r_SiII_SiIII = metals_nt.r_SiII_SiIII
                ),
                F_bar = F_bar1
            )
        )[:, 1] .-
            (metals_nt.f_SiIII / (1 - F_bar1))^2 .- (0.34 * metals_nt.f_SiII / (1 - F_bar1))^2,
        label = L"z = %$z1", color = c1
    )
    lines!(
        ax3, qs, first.(
            LyαTopEFT.metal_correction.(
                qs, z2; params = LyαTopEFT.NuissanceParameters{Float64}(;
                    f_SiIII = metals_nt.f_SiIII,
                    f_SiII = metals_nt.f_SiII,
                    r_SiIIa = metals_nt.r_SiIIa,
                    r_SiII_SiIII = metals_nt.r_SiII_SiIII
                ),
                F_bar = F_bar2
            )
        )[:, 1] .-
            (metals_nt.f_SiIII / (1 - F_bar2))^2 .- (0.34 * metals_nt.f_SiII / (1 - F_bar2))^2,
        label = L"z = %$z2", color = c2
    )
    linkxaxes!(ax1, ax3)

    ax4 = Makie.Axis(f[2, 2]; title = L"C_\text{SiII‐SiII}\text{ (additive)}", ylabel = L"\left[\mathrm{km}\,\mathrm{s}^{-1}\right]")
    lines!(
        ax4, qs, last.(
            LyαTopEFT.metal_correction.(
                qs, z1; params = LyαTopEFT.NuissanceParameters{Float64}(;
                    f_SiII_SiII = metals_nt.f_SiII_SiII,
                    k_SiII_SiII = metals_nt.k_SiII_SiII,
                ),
                F_bar = F_bar1
            )
        )[:, 1], label = L"z = %$z1", color = c1
    )
    lines!(
        ax4, qs, last.(
            LyαTopEFT.metal_correction.(
                qs, z2; params = LyαTopEFT.NuissanceParameters{Float64}(;
                    f_SiII_SiII = metals_nt.f_SiII_SiII,
                    k_SiII_SiII = metals_nt.k_SiII_SiII,
                ),
                F_bar = F_bar2
            )
        )[:, 1], label = L"z = %$z2", color = c2
    )
    vlines!(ax4, metals_nt.k_SiII_SiII; linewidth = 1, linestyle = :dot, color = c3)
    axislegend(ax4, [LineElement(color = c3, linestyle = :dot, linewidth = 1)], [L"k_{\text{SiII‐SiII}}"]; padding = (3, 3, 0, 0))
    linkxaxes!(ax2, ax4)

    ax5 = Makie.Axis(f[3, 1:2]; title = L"C_\text{HCD}")
    lines!(
        ax5, qs,
        LyαTopEFT.hcd_correction.(
            qs, Ref(LyαTopEFT.compute_hcd_params(z1, nuissance))
        ), label = L"z = %$z1", color = c1
    )
    linestyles = [:dot, :dash, :dashdot, :dashdotdot]
    hcds = [:f_HCD_LLS, :f_HCD_subDLA, :f_HCD_smallDLA, :f_HCD_largeDLA]
    for (i, sym) in enumerate(hcds)
        hcd_params = LyαTopEFT.compute_hcd_params(z1, LyαTopEFT.NuissanceParameters{Float64}(; sym => getproperty(nuissance, sym)))
        lines!(
            ax5, qs, LyαTopEFT.hcd_correction.(qs, Ref(hcd_params)), color = c1, alpha = 0.5, linestyle = linestyles[i], linewidth = 1
        )
    end
    lines!(
        ax5, qs,
        LyαTopEFT.hcd_correction.(
            qs, Ref(LyαTopEFT.compute_hcd_params(z2, nuissance))
        ), label = L"z = %$z2", color = c2
    )
    # for (i, sym) in enumerate(hcds)
    #     lines!(
    #         ax5, qs, LyαTopEFT.hcd_correction.(
    #             qs, z2; params = LyαTopEFT.NuissanceParameters{Float64}(; sym => getproperty(nuissance, sym))
    #         )[:, 1], color = (Makie.wong_colors()[6], 0.5), linestyle = linestyles[i], linewidth = 1
    #     )
    # end
    axislegend(
        ax5,
        [LineElement(color = c1, alpha = 0.5, linestyle = linestyles[i], linewidth = 1) for i in 1:4],
        [LyαTopEFT.getprettylabel(sym) for sym in hcds];
        padding = (3, 3, 0, 0), rowgap = 0
    )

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

@info "Plots saved"

# %% Baseline correlation matrix
@info "Computing FIM for mock data..."

_data_mock = gaussian_analysis ? merge(data_mock, (; Σ = Diagonal(vec(data_mock.σ) .^ 2))) : data_mock
m_mock = LyαTopEFT.model_1d(ps1d_raw, _data_mock; F_bar)
params_nt = (;
    nuissance = nuissance_log_nt,
    bias = bias_nt,
)

FIM_mock, C_mock, σ_mock, corr_mock = fisher_computation(m_mock, params_nt, "mock-gaussian=$(gaussian_analysis)")
@info "FIM computed"

# %% Plot correlation matrix
let
    var_names = LyαTopEFT.getprettylabel.(Symbol.(last.(Base.split.(ComponentArrays.labels(ComponentVector(params_nt)), "."))))
    n_vars = length(var_names)

    f = Figure(size = (440, 360), fontsize = 11)
    ax = Makie.Axis(
        f[1, 1];
        aspect = DataAspect(),
        xticks = (1:n_vars, var_names),
        xticklabelrotation = 45,
        yticks = (1:n_vars, reverse(var_names)),
    )
    mask = [i >= j for i in 1:n_vars, j in 1:n_vars]
    corr_mask = Matrix(corr_mock) .* mask
    corr_mask[.!mask] .= NaN
    hm = heatmap!(
        ax,
        reverse(corr_mask, dims = 1)',
        colormap = :vik,
        colorrange = (-1, 1),
        nan_color = :white
    )
    for i in 1:n_vars
        for j in 1:i
            i_rev = n_vars - i + 1
            if abs(corr_mock[j, i]) >= 0.4
                text!(
                    ax, j, i_rev,
                    text = string(round(corr_mock[j, i], digits = 2)),
                    align = (:center, :center),
                    fontsize = 7,
                    color = :white #abs(corr_mock[j, i]) >= 0.5 ? :white : :black,
                )
            end
        end
    end
    Colorbar(f[1, 2], hm, label = "Correlation")
    save(joinpath(resultdir, "02-corr-mock-gaussian=$(gaussian_analysis).pdf"), f; backend = CairoMakie, pt_per_unit = 1)
    f
end
