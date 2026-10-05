# %% Setup
include("00-setup.jl")

# %% Read Mock
data_mock, _, bias_nt, metals_nt, hcd_nt = load_data(:MOCK, zs, datadir = datadir, gaussian = gaussian_analysis);
nuissance_nt = to_log_params(merge(metals_nt, hcd_nt))
@info "Mock data loaded"
# %% Import Fisher matrices
# Aₛ nₛ
params_nt = (; Aₛ1e9 = Aₛ * 1.0e9, nₛ = nₛ, nuissance = nuissance_nt, bias = bias_nt)
θ = ComponentArray(params_nt)
# Aₛ nₛ αₛ
params_run_nt = (; Aₛ1e9 = Aₛ * 1.0e9, nₛ = nₛ, αₛ = αₛ, nuissance = nuissance_nt, bias = bias_nt)
θ_run = ComponentArray(params_run_nt)
# Aₛ nₛ αₛ βₛ
params_run_run_nt = (; Aₛ1e9 = Aₛ * 1.0e9, nₛ = nₛ, αₛ = αₛ, βₛ = βₛ, nuissance = nuissance_nt, bias = bias_nt)
θ_run_run = ComponentArray(params_run_run_nt)
# Δ²star nstar
params_comp_nt = (; δΔ2star = 0.0, δnstar = 0.0, nuissance = nuissance_nt, bias = bias_nt)
θ_comp = ComponentArray(params_comp_nt)
# Δ²star nstar αstar
params_comp_run_nt = (; δΔ2star = 0.0, δnstar = 0.0, δαstar = 0.0, nuissance = nuissance_nt, bias = bias_nt)
θ_comp_run = ComponentArray(params_comp_run_nt)

# Load the FIMs
F = jldopen(joinpath(resultdir, "FIM-Asns-gaussian=$(gaussian_analysis).jld2"))["FIM"]
F_run = jldopen(joinpath(resultdir, "FIM-Asnsαs-gaussian=$(gaussian_analysis).jld2"))["FIM"]
corr_run = jldopen(joinpath(resultdir, "FIM-Asnsαs-gaussian=$(gaussian_analysis).jld2"))["corr"]
F_run_run = jldopen(joinpath(resultdir, "FIM-Asnsαsβs-gaussian=$(gaussian_analysis).jld2"))["FIM"]
corr_run_run = jldopen(joinpath(resultdir, "FIM-Asnsαsβs-gaussian=$(gaussian_analysis).jld2"))["corr"]
F_comp = jldopen(joinpath(resultdir, "FIM-Δ2starnstar-gaussian=$(gaussian_analysis).jld2"))["FIM"]
corr_comp = jldopen(joinpath(resultdir, "FIM-Δ2starnstar-gaussian=$(gaussian_analysis).jld2"))["corr"]
F_comp_run = jldopen(joinpath(resultdir, "FIM-Δ2starnstarαstar-gaussian=$(gaussian_analysis).jld2"))["FIM"]
F_comp_fr = jldopen(joinpath(resultdir, "FIM-Δ2starnstar-fullrange-gaussian=$(gaussian_analysis).jld2"))["FIM"]

@info "Read FIMs from files"

# %% Sample Planck
df_planck_run = sample_from_planck(θ_run, false)
df_planck_run_run = sample_from_planck(θ_run_run, true)

# %% Analysis for primordial parameters
@info "Analyzing primordial parameters"
# Priors 10%
# F_prior = default_prior(θ)
F_prior_run = let
    prior = ComponentMatrix(zeros(size(F_run)), ComponentArrays.getaxes(F_run))
    vars = [:Aₛ1e9, :nₛ, :αₛ]
    cov = Symmetric(StatsBase.cov(Matrix(df_planck_run[!, vars])))
    view(prior, vars, vars) .+= inv(cov)
    prior_to_fisher!(prior, prior_from_scenario(:conservative, θ_run))
end
F_prior_run_moderate = prior_to_fisher!(copy(F_prior_run), prior_from_scenario(:moderate, θ_run))
F_prior_run_aggressive = prior_to_fisher!(copy(F_prior_run), prior_from_scenario(:aggressive, θ_run))

# df = sample_from_fisher(θ, F; F_prior = F_prior, vars = (:Aₛ1e9, :nₛ))
df_run = sample_from_fisher(θ_run, F_run; F_prior = F_prior_run, vars = (:Aₛ1e9, :nₛ, :αₛ))
df_run_moderate = sample_from_fisher(θ_run, F_run; F_prior = F_prior_run_moderate, vars = (:Aₛ1e9, :nₛ, :αₛ))
df_run_aggressive = sample_from_fisher(θ_run, F_run; F_prior = F_prior_run_aggressive, vars = (:Aₛ1e9, :nₛ, :αₛ))
@info "Sampled from Fisher matrix"

# %% Plotting primordial parameters
let
    scale = 440 / 600
    f = Figure(size = (440 / scale, 440 / scale); fontsize = 11 / scale, linewidth = 1)

    gs = GridLayout(f[1, 1])

    pairplot(
        gs[1:3, 1:3],
        PairPlots.Series(df_run[!, [:Aₛ1e9, :nₛ, :αₛ]]; color = scenario_attrs[:conservative][:color])
            => (PairPlots.Contourf(alpha = 0.75, sigmas = [1, 2], bandwidth = 2), PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linestyle = scenario_attrs[:conservative][:linestyle], linewidth = 1.5), PairPlots.MarginDensity(bandwidth = 2, linestyle = scenario_attrs[:conservative][:linestyle], linewidth = 2), PairPlots.MarginQuantileText()),
        PairPlots.Series(df_run_moderate[!, [:Aₛ1e9, :nₛ, :αₛ]]; color = scenario_attrs[:moderate][:color])
            => (PairPlots.Contourf(alpha = 0.75, sigmas = [1, 2], bandwidth = 2), PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linestyle = scenario_attrs[:moderate][:linestyle], linewidth = 1.5), PairPlots.MarginDensity(bandwidth = 2, linestyle = scenario_attrs[:moderate][:linestyle], linewidth = 2), PairPlots.MarginQuantileText()),
        PairPlots.Series(df_run_aggressive[!, [:Aₛ1e9, :nₛ, :αₛ]]; color = scenario_attrs[:aggressive][:color])
            => (PairPlots.Contourf(alpha = 0.75, sigmas = [1, 2], bandwidth = 2), PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linestyle = scenario_attrs[:aggressive][:linestyle], linewidth = 1.5), PairPlots.MarginDensity(bandwidth = 2, linestyle = scenario_attrs[:aggressive][:linestyle], linewidth = 2), PairPlots.MarginQuantileText()),
        PairPlots.Series(df_planck_run[!, [:Aₛ1e9, :nₛ, :αₛ]]; color = scenario_attrs[:planck][:color])
            => (PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linestyle = scenario_attrs[:planck][:linestyle], linewidth = 1.5),),
        labels = Dict(
            :Aₛ1e9 => L"A_\mathrm{s} \cdot 10^9",
            :nₛ => L"n_\mathrm{s}",
            :αₛ => L"\alpha_\mathrm{s}",
        ),
        bodyaxis = (xgridvisible = true, ygridvisible = true),
        diagaxis = (xgridvisible = true, ygridvisible = true)
    )
    Legend(
        gs[1, 3],
        [[LineElement(; scenario_attrs[:planck]..., linewidth = 2)], [LineElement(; scenario_attrs[:conservative]..., linewidth = 2), LineElement(; scenario_attrs[:moderate]..., linewidth = 2), LineElement(; scenario_attrs[:aggressive]..., linewidth = 2)]],
        [["Planck only"], ["Conservative", "Moderate", "Aggressive"]],
        ["", "Scenarios"];
        tellwidth = false,
        tellheight = false,
        framevisible = false,
    )
    save(joinpath(resultdir, "06-pairplot-primordial-run.pdf"), f)
end

# %% Analysis for primordial parameters
@info "Analyzing primordial parameters with running of running"
# Priors 10%
# F_prior = default_prior(θ)
F_prior_run_run = let
    prior = ComponentMatrix(zeros(size(F_run_run)), ComponentArrays.getaxes(F_run_run))
    vars = [:Aₛ1e9, :nₛ, :αₛ, :βₛ]
    cov = Symmetric(StatsBase.cov(Matrix(df_planck_run_run[!, vars])))
    view(prior, vars, vars) .+= inv(cov)
    prior_to_fisher!(prior, prior_from_scenario(:conservative, θ_run_run))
end
F_prior_run_run_moderate = prior_to_fisher!(copy(F_prior_run_run), prior_from_scenario(:moderate, θ_run_run))

F_prior_run_run_aggressive = prior_to_fisher!(copy(F_prior_run_run_moderate), prior_from_scenario(:aggressive, θ_run_run))

# df = sample_from_fisher(θ, F; F_prior = F_prior, vars = (:Aₛ1e9, :nₛ))
df_run_run = sample_from_fisher(θ_run_run, F_run_run; F_prior = F_prior_run_run, vars = (:Aₛ1e9, :nₛ, :αₛ, :βₛ))
df_run_run_moderate = sample_from_fisher(θ_run_run, F_run_run; F_prior = F_prior_run_run_moderate, vars = (:Aₛ1e9, :nₛ, :αₛ, :βₛ))
df_run_run_aggressive = sample_from_fisher(θ_run_run, F_run_run; F_prior = F_prior_run_run_aggressive, vars = (:Aₛ1e9, :nₛ, :αₛ, :βₛ))
@info "Sampled from Fisher matrix"

# %% Plotting primordial parameters with running of running
let
    scale = 440 / 600
    f = Figure(size = (440 / scale, 440 / scale); fontsize = 11 / scale, linewidth = 1)

    gs = GridLayout(f[1, 1])

    pairplot(
        gs[1:4, 1:4],
        PairPlots.Series(df_run_run[!, [:Aₛ1e9, :nₛ, :αₛ, :βₛ]]; color = scenario_attrs[:conservative][:color])
            => (PairPlots.Contourf(alpha = 0.75, sigmas = [1, 2], bandwidth = 2), PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linestyle = scenario_attrs[:conservative][:linestyle], linewidth = 1.5), PairPlots.MarginDensity(bandwidth = 2, linestyle = scenario_attrs[:conservative][:linestyle], linewidth = 2), PairPlots.MarginQuantileText()),
        PairPlots.Series(df_run_run_moderate[!, [:Aₛ1e9, :nₛ, :αₛ, :βₛ]]; color = scenario_attrs[:moderate][:color])
            => (PairPlots.Contourf(alpha = 0.75, sigmas = [1, 2], bandwidth = 2), PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linestyle = scenario_attrs[:moderate][:linestyle], linewidth = 1.5), PairPlots.MarginDensity(bandwidth = 2, linestyle = scenario_attrs[:moderate][:linestyle], linewidth = 2), PairPlots.MarginQuantileText()),
        PairPlots.Series(df_run_run_aggressive[!, [:Aₛ1e9, :nₛ, :αₛ, :βₛ]]; color = scenario_attrs[:aggressive][:color])
            => (PairPlots.Contourf(alpha = 0.75, sigmas = [1, 2], bandwidth = 2), PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linestyle = scenario_attrs[:aggressive][:linestyle], linewidth = 1.5), PairPlots.MarginDensity(bandwidth = 2, linestyle = scenario_attrs[:aggressive][:linestyle], linewidth = 2), PairPlots.MarginQuantileText()),
        PairPlots.Series(df_planck_run_run[!, [:Aₛ1e9, :nₛ, :αₛ, :βₛ]]; color = scenario_attrs[:planck][:color])
            => (PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linestyle = scenario_attrs[:planck][:linestyle], linewidth = 1.5),),
        labels = Dict(
            :Aₛ1e9 => L"A_\mathrm{s} \cdot 10^9",
            :nₛ => L"n_\mathrm{s}",
            :αₛ => L"\alpha_\mathrm{s}",
            :βₛ => L"\beta_\mathrm{s}",
        ),
        bodyaxis = (xgridvisible = true, ygridvisible = true),
        diagaxis = (xgridvisible = true, ygridvisible = true)
    )
    Legend(
        gs[1, 4],
        [[LineElement(; scenario_attrs[:planck]..., linewidth = 2)], [LineElement(; scenario_attrs[:conservative]..., linewidth = 2), LineElement(; scenario_attrs[:moderate]..., linewidth = 2), LineElement(; scenario_attrs[:aggressive]..., linewidth = 2)]],
        [["Planck only"], ["Conservative", "Moderate", "Aggressive"]],
        ["", "Scenarios"];
        tellwidth = false,
        tellheight = false,
        framevisible = false,
    )
    save(joinpath(resultdir, "06-pairplot-primordial-run-run.pdf"), f)
end

# %% Example linear power spectra plot
using Printf
let
    f = Figure(size = (440, 440); fontsize = 11, palette = (; color = Makie.ColorSchemes.batlow10))
    ax = Makie.Axis(
        f[1, 1],
        xscale = log10, yscale = log10,
        xlabel = L"k\quad \left[h\;\mathrm{Mpc}^{-1}\right]", ylabel = L"\frac{k^3}{2\pi^2}\,P(k)",
        limits = ((1.0e-1, 1.0e2), (1.0e-1, 1.0e3)),
        yminorticksvisible = true, yminorgridvisible = true,
        yminorticks = IntervalsBetween(9),
        xminorticksvisible = true, xminorgridvisible = true,
        xminorticks = IntervalsBetween(9),
    )

    transfer_square = CLASS.get_matter_transfer_square(collect(kslin), Aₛ, nₛ; cl = cl)
    samples = df_run_run[1:9, :]
    ls = map(eachrow(sort!(samples, [:αₛ]))) do i
        lines!(
                ax,
                kslin,
                kslin .^ 3 ./ (2 * π^2) .* LyαTopEFT.pslin_ΛαβCDM(transfer_square, kslin, Aₛ, nₛ, i[:αₛ], i[:βₛ]).(kslin);
                linewidth = 1.5
            ), L" \alpha_\mathrm{s} = %$(@sprintf(\"%+1.3f\",i[:αₛ])),\; \beta_\mathrm{s} = %$(@sprintf(\"%+1.3f\",i[:βₛ]))"
    end
    axislegend(ax, first.(ls), last.(ls), orientation = :horizontal, nbanks = 3, labelsize = 7, rowgap = 0, colgap = 3, position = :rt)

    save(joinpath(resultdir, "06-example-ps-run-run.pdf"), f)
    f
end

# %% Analysis for compressed parameters

@info "Analyzing compressed parameters"
# Priors 10%
F_prior_comp = prior_to_fisher!(ComponentMatrix(zeros(size(F_comp)), ComponentArrays.getaxes(F_comp)), prior_from_scenario(:conservative, θ_comp))
F_prior_comp_moderate = prior_to_fisher!(ComponentMatrix(zeros(size(F_comp)), ComponentArrays.getaxes(F_comp)), prior_from_scenario(:moderate, θ_comp))
F_prior_comp_agressive = prior_to_fisher!(ComponentMatrix(zeros(size(F_comp)), ComponentArrays.getaxes(F_comp)), prior_from_scenario(:aggressive, θ_comp))
# F_prior_comp_run = default_prior(θ_comp_run)

df_comp = sample_from_fisher(θ_comp, F_comp; F_prior = F_prior_comp, vars = (:δΔ2star, :δnstar))
df_comp_moderate = sample_from_fisher(θ_comp, F_comp; F_prior = F_prior_comp_moderate, vars = (:δΔ2star, :δnstar))
df_comp_agressive = sample_from_fisher(θ_comp, F_comp; F_prior = F_prior_comp_agressive, vars = (:δΔ2star, :δnstar))
@info "Sampled from Fisher matrix"

# %% Plotting compressed parameters
let
    scale = 440 / 600
    f = Figure(size = (440 / scale, 440 / scale); fontsize = 11 / scale, linewidth = 1)

    gs = GridLayout(f[1, 1])

    pairplot(
        gs[1:2, 1:2],
        PairPlots.Series(df_comp[!, [:δΔ2star, :δnstar]]; color = scenario_attrs[:conservative][:color])
            => (PairPlots.Contourf(alpha = 0.75, sigmas = [1, 2], bandwidth = 2), PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linewidth = 2, linestyle = scenario_attrs[:conservative][:linestyle]), PairPlots.MarginDensity(bandwidth = 2, linewidth = 2, linestyle = scenario_attrs[:conservative][:linestyle]), PairPlots.MarginQuantileText()),
        PairPlots.Series(df_comp_moderate[!, [:δΔ2star, :δnstar]]; color = scenario_attrs[:moderate][:color])
            => (PairPlots.Contourf(alpha = 0.75, sigmas = [1, 2], bandwidth = 2), PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linewidth = 2, linestyle = scenario_attrs[:moderate][:linestyle]), PairPlots.MarginDensity(bandwidth = 2, linewidth = 2, linestyle = scenario_attrs[:moderate][:linestyle]), PairPlots.MarginQuantileText()),
        PairPlots.Series(df_comp_agressive[!, [:δΔ2star, :δnstar]]; color = scenario_attrs[:aggressive][:color])
            => (PairPlots.Contourf(alpha = 0.75, sigmas = [1, 2], bandwidth = 2), PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linewidth = 2, linestyle = scenario_attrs[:aggressive][:linestyle]), PairPlots.MarginDensity(bandwidth = 2, linewidth = 2, linestyle = scenario_attrs[:aggressive][:linestyle]), PairPlots.MarginQuantileText()),
        # PairPlots.Series(df_comp_run[!, [:δΔ2star, :δnstar]], scenario_attrs[:conservative]...)
        #     => (PairPlots.Contourf(alpha = 0.75, sigmas = [1, 2], bandwidth = 2), PairPlots.MarginDensity(bandwidth = 2), PairPlots.MarginQuantileText()),
        # planck_samples_run[!, [:δΔ2star, :δnstar]] => (PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, color = c3), PairPlots.MarginDensity(bandwidth = 2, color = c3)),
        labels = Dict(
            :δΔ2star => L"\Delta\left(\Delta^2_\star\right)",
            :δnstar => L"\Delta n_\star",
            :δαstar => L"\Delta\alpha_\star",
        ),
        bodyaxis = (xgridvisible = true, ygridvisible = true),
        diagaxis = (xgridvisible = true, ygridvisible = true)
    )
    Legend(
        gs[1, 2],
        [[LineElement(; scenario_attrs[:conservative]..., linewidth = 2), LineElement(; scenario_attrs[:moderate]..., linewidth = 2), LineElement(; scenario_attrs[:aggressive]..., linewidth = 2)]],
        [["Conservative", "Moderate", "Aggressive"]],
        ["Scenarios"],
        tellwidth = false,
        tellheight = false,
        framevisible = false,
    )
    save(joinpath(resultdir, "06-pairplot-compressed-gaussian=$(gaussian_analysis).pdf"), f; pt_per_unit = scale)
end
# %% Analysis for compressed parameters for full DESI range of data

@info "Analyzing compressed parameters"
# Load DESI as reference
df_comp_desi = DataFrame(
    rand(
        MvNormal(
            Vector(θ_comp[(:δΔ2star, :δnstar)]),
            Symmetric(
                [
                    0.032^2 (-0.1738 * 0.032 * 0.019);
                    (-0.1738 * 0.032 * 0.019) 0.019^2
                ]
            )
        ), 100_000
    )', ComponentArrays.labels(θ_comp[(:δΔ2star, :δnstar)])
)

F_prior_comp_fr_conservative = prior_to_fisher!(
    ComponentMatrix(zeros(size(F_comp_fr)), ComponentArrays.getaxes(F_comp_fr)), prior_from_scenario(:conservative, params_comp_nt)
)
F_prior_comp_fr_moderate = prior_to_fisher!(
    ComponentMatrix(zeros(size(F_comp_fr)), ComponentArrays.getaxes(F_comp_fr)), prior_from_scenario(:moderate, params_comp_nt)
)
F_prior_comp_fr_aggressive = prior_to_fisher!(
    ComponentMatrix(zeros(size(F_comp_fr)), ComponentArrays.getaxes(F_comp_fr)), prior_from_scenario(:aggressive, params_comp_nt)
)
F_prior_comp_fr_fix = prior_to_fisher!(
    ComponentMatrix(zeros(size(F_comp_fr)), ComponentArrays.getaxes(F_comp_fr)),
    merge_recursive(
        prior_from_scenario(:aggressive, params_comp_nt),
        (;
            bias = (;
                α_β = Normal(params_comp_nt.bias.α_β, 1.0e-10),
                γ_β = Normal(params_comp_nt.bias.γ_β, 1.0e-10),
                α_ct = Normal(params_comp_nt.bias.α_ct, 1.0e-10),
                γ_ct = Normal(params_comp_nt.bias.γ_ct, 1.0e-10),
            ),
        )
    )
)
F_prior_comp_fr_fix_flux = prior_to_fisher!(
    ComponentMatrix(zeros(size(F_comp_fr)), ComponentArrays.getaxes(F_comp_fr)),
    merge_recursive(
        prior_from_scenario(:aggressive, params_comp_nt),
        (;
            bias = (;
                α_β = Normal(params_comp_nt.bias.α_β, 1.0e-10),
                γ_β = Normal(params_comp_nt.bias.γ_β, 1.0e-10),
                α_F = Normal(params_comp_nt.bias.α_F, 1.0e-10),
                γ_F = Normal(params_comp_nt.bias.γ_F, 1.0e-10),
                α_ct = Normal(params_comp_nt.bias.α_ct, 1.0e-10),
                γ_ct = Normal(params_comp_nt.bias.γ_ct, 1.0e-10),
            ),
        )
    )
)

df_comp_fr_conservative = sample_from_fisher(θ_comp, F_comp_fr; F_prior = F_prior_comp_fr_conservative, vars = (:δΔ2star, :δnstar, :nuissance))
df_comp_fr_moderate = sample_from_fisher(θ_comp, F_comp_fr; F_prior = F_prior_comp_fr_moderate, vars = (:δΔ2star, :δnstar, :nuissance))
df_comp_fr_aggressive = sample_from_fisher(θ_comp, F_comp_fr; F_prior = F_prior_comp_fr_aggressive, vars = (:δΔ2star, :δnstar, :nuissance))
df_comp_fr_fix = sample_from_fisher(θ_comp, F_comp_fr; F_prior = F_prior_comp_fr_fix, vars = (:δΔ2star, :δnstar, :nuissance))
df_comp_fr_fix_flux = sample_from_fisher(θ_comp, F_comp_fr; F_prior = F_prior_comp_fr_fix_flux, vars = (:δΔ2star, :δnstar, :nuissance))

@info "Sampled"
# %% Cut away samples outside prior range for the nuissance parameters
default_priors = LyαTopEFT.default_prior_nuissance()
for (k, v) in pairs(default_priors)
    if Symbol("nuissance.$k") in propertynames(df_comp_fr_conservative)
        upper = v.b
        # Enforce prior
        df_comp_fr_fix = filter(r -> v.a .<= r["nuissance.$k"] .<= upper, df_comp_fr_fix)
        df_comp_fr_fix_flux = filter(r -> v.a .<= r["nuissance.$k"] .<= upper, df_comp_fr_fix_flux)
        df_comp_fr_conservative = filter(r -> v.a .<= r["nuissance.$k"] .<= upper, df_comp_fr_conservative)
        df_comp_fr_moderate = filter(r -> v.a .<= r["nuissance.$k"] .<= upper, df_comp_fr_moderate)
        df_comp_fr_aggressive = filter(r -> v.a .<= r["nuissance.$k"] .<= upper, df_comp_fr_aggressive)
    end
end
# %% Plotting compressed parameters for full DESI range of data
let
    scale = 440 / 600
    f = Figure(size = (440 / scale, 440 / scale); fontsize = 11 / scale, linewidth = 1)

    gs = GridLayout(f[1, 1])

    pairplot(
        gs[1:2, 1:2],
        PairPlots.Series(df_comp_fr_conservative[!, ["δΔ2star", "δnstar"]]; color = scenario_attrs[:conservative][:color])
            => (PairPlots.Contourf(alpha = 0.75, sigmas = [1, 2], bandwidth = 2), PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linewidth = 1, linestyle = scenario_attrs[:conservative][:linestyle]), PairPlots.MarginDensity(bandwidth = 2, linewidth = 2, linestyle = scenario_attrs[:conservative][:linestyle]), PairPlots.MarginQuantileText()),
        PairPlots.Series(df_comp_fr_moderate[!, ["δΔ2star", "δnstar"]]; color = scenario_attrs[:moderate][:color])
            => (PairPlots.Contourf(alpha = 0.75, sigmas = [1, 2], bandwidth = 2), PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linewidth = 1, linestyle = :solid), PairPlots.MarginDensity(bandwidth = 2, linewidth = 2, linestyle = :solid), PairPlots.MarginQuantileText()),
        PairPlots.Series(df_comp_fr_aggressive[!, ["δΔ2star", "δnstar"]]; color = scenario_attrs[:aggressive][:color])
            => (PairPlots.Contourf(alpha = 0.75, sigmas = [1, 2], bandwidth = 2), PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linewidth = 1, linestyle = :solid), PairPlots.MarginDensity(bandwidth = 2, linewidth = 2, linestyle = :solid), PairPlots.MarginQuantileText()),
        PairPlots.Series(df_comp_desi[!, [:δΔ2star, :δnstar]]; color = :red)
            => (PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linewidth = 2, linestyle = :dot), PairPlots.MarginDensity(bandwidth = 2, linewidth = 2, linestyle = :dot)),
        labels = Dict(
            :δΔ2star => L"\Delta\left(\Delta^2_\star\right)",
            :δnstar => L"\Delta n_\star",
        ),
        bodyaxis = (xgridvisible = true, ygridvisible = true),
        diagaxis = (xgridvisible = true, ygridvisible = true)
    )
    Legend(
        gs[1, 2],
        [[LineElement(; color = :red, linewidth = 2, linestyle = :dot)], [LineElement(; scenario_attrs[:conservative]..., linewidth = 2), LineElement(; scenario_attrs[:moderate]..., linewidth = 2), LineElement(; scenario_attrs[:aggressive]..., linewidth = 2)]],
        [["DESI (Chaves-Montero+26)"], ["Conservative", "Moderate", "Aggressive"]],
        [nothing, "Scenarios"],
        tellwidth = false,
        tellheight = false,
        framevisible = false,
        groupgap = 0,
        titlegap = 0
    )
    save(joinpath(resultdir, "06-pairplot-compressed-fullrange-gaussian=$(gaussian_analysis).pdf"), f; pt_per_unit = scale)
end

# Plot the compressed constraints but this time for the fix, fix_flux combination
let
    scale = 440 / 600
    f = Figure(size = (440 / scale, 440 / scale); fontsize = 11 / scale, linewidth = 1)

    gs = GridLayout(f[1, 1])

    pairplot(
        gs[1:2, 1:2],
        PairPlots.Series(df_comp_fr_aggressive[!, ["δΔ2star", "δnstar"]]; color = scenario_attrs[:aggressive][:color])
            => (PairPlots.Contourf(alpha = 0.75, sigmas = [1, 2], bandwidth = 2), PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linewidth = 1, linestyle = scenario_attrs[:aggressive][:linestyle]), PairPlots.MarginDensity(bandwidth = 2, linewidth = 2, linestyle = scenario_attrs[:aggressive][:linestyle]), PairPlots.MarginQuantileText()),
        PairPlots.Series(df_comp_fr_fix[!, ["δΔ2star", "δnstar"]]; color = Makie.ColorSchemes.batlowS[2])
            => (PairPlots.Contourf(alpha = 0.75, sigmas = [1, 2], bandwidth = 2), PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linewidth = 1, linestyle = :solid), PairPlots.MarginDensity(bandwidth = 2, linewidth = 2, linestyle = :solid), PairPlots.MarginQuantileText()),
        PairPlots.Series(df_comp_fr_fix_flux[!, ["δΔ2star", "δnstar"]]; color = Makie.ColorSchemes.batlowS[5])
            => (PairPlots.Contourf(alpha = 0.75, sigmas = [1, 2], bandwidth = 2), PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linewidth = 1, linestyle = :solid), PairPlots.MarginDensity(bandwidth = 2, linewidth = 2, linestyle = :solid), PairPlots.MarginQuantileText()),
        PairPlots.Series(df_comp_desi[!, [:δΔ2star, :δnstar]]; color = :red)
            => (PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linewidth = 2, linestyle = :dot), PairPlots.MarginDensity(bandwidth = 2, linewidth = 2, linestyle = :dot)),
        labels = Dict(
            :δΔ2star => L"\Delta\left(\Delta^2_\star\right)",
            :δnstar => L"\Delta n_\star",
        ),
        bodyaxis = (xgridvisible = true, ygridvisible = true),
        diagaxis = (xgridvisible = true, ygridvisible = true)
    )
    Legend(
        gs[1, 2],
        [[LineElement(; color = Makie.ColorSchemes.batlowS[5], linewidth = 2), LineElement(; color = Makie.ColorSchemes.batlowS[2], linewidth = 2), LineElement(; color = :red, linewidth = 2, linestyle = :dot)], [LineElement(; scenario_attrs[:aggressive]..., linewidth = 2)]],
        [["Fix EFT w/ flux", "Fix EFT w/o flux", "DESI (Chaves-Montero+26)"], ["Aggressive"]],
        [nothing, "Scenarios"],
        tellwidth = false,
        tellheight = false,
        framevisible = false,
        groupgap = 0,
        titlegap = 0
    )
    save(joinpath(resultdir, "06-pairplot-compressed-fullrange-fix-eft-gaussian=$(gaussian_analysis).pdf"), f; pt_per_unit = scale)
end

# %% PCA analysis in primordial parameters
@info "PCA analysis in primordial parameters"
λ_run, V_run = eigen(Matrix(F_run));
σ_pc_run = 1.0 ./ sqrt.(abs.(λ_run));

# %% Plot PCA decomposition
let
    param_names = LyαTopEFT.getprettylabel.(Symbol.(last.(split.(ComponentArrays.labels(θ_run), "."))))
    n_params = length(param_names)

    f = Figure(size = (440, 350), fontsize = 11)
    # Correlation matrix
    ax = Makie.Axis(
        f[1, 1];
        aspect = DataAspect(),
        xticks = (1:n_params, param_names),
        xticklabelrotation = 45,
        yticks = (1:n_params, reverse(param_names)),
        yticklabelsize = 9,
        xticklabelsize = 9,
    )
    mask = [i >= j for i in 1:n_params, j in 1:n_params]
    corr_run_mask = Matrix(corr_run) .* mask
    corr_run_mask[.!mask] .= NaN
    hm = heatmap!(
        ax,
        reverse(corr_run_mask, dims = 1)',
        colormap = :vik,
        colorrange = (-1, 1),
        nan_color = :white
    )
    for i in 1:n_params
        for j in 1:i
            i_rev = n_params - i + 1
            if abs(corr_run_mask[i, j]) >= 0.4
                text!(
                    ax, j, i_rev,
                    text = string(round(corr_run_mask[i, j], digits = 2)),
                    align = (:center, :center),
                    fontsize = 6,
                    color = :white,
                )
            end
        end
    end
    Colorbar(f[1, 2], hm, label = "Correlation")
    save(joinpath(resultdir, "06-corr-prim-run-gaussian=$(gaussian_analysis).pdf"), f)

    f = Figure(size = (440, 360), fontsize = 11)
    # Eigenvector heatmap
    pc_labels = ["PC$i\nσ=$(round(σ_pc_run[i], sigdigits = 2))" for i in eachindex(λ_run)]
    ax = Makie.Axis(
        f[1, 1],
        aspect = DataAspect(),
        xticks = (1:n_params, param_names),
        xticklabelrotation = π / 4,
        xticklabelsize = 9,
        yticks = (1:n_params, pc_labels),
        yticklabelsize = 6,
    )
    hm2 = heatmap!(ax, V_run, colormap = :vik, colorrange = (-1, 1))
    for i in eachindex(λ_run), j in eachindex(λ_run)
        if abs(V_run[j, i]) >= 0.4
            text!(
                ax, j, i,
                text = string(round(V_run[j, i], digits = 2)),
                align = (:center, :center),
                fontsize = 6,
                color = :white,
            )
        end
    end
    Colorbar(f[1, 2], hm2, label = "Component weight")

    save(joinpath(resultdir, "06-PCA-decomposition-prim-run-gaussian=$(gaussian_analysis).pdf"), f)
    f
end
@info "Done"

# %% PCA analysis in primordial parameters with running of running
@info "PCA analysis in primordial parameters with running of running"
λ_run_run, V_run_run = eigen(Matrix(F_run_run));
σ_pc_run_run = 1.0 ./ sqrt.(abs.(λ_run_run));

# %% Plot PCA decomposition
let
    param_names = LyαTopEFT.getprettylabel.(Symbol.(last.(split.(ComponentArrays.labels(θ_run_run), "."))))
    n_params = length(param_names)

    f = Figure(size = (440, 350), fontsize = 11)
    # Correlation matrix
    ax = Makie.Axis(
        f[1, 1];
        aspect = DataAspect(),
        xticks = (1:n_params, param_names),
        xticklabelrotation = 45,
        yticks = (1:n_params, reverse(param_names)),
        yticklabelsize = 9,
        xticklabelsize = 9,
    )
    mask = [i >= j for i in 1:n_params, j in 1:n_params]
    corr_run_run_mask = Matrix(corr_run_run) .* mask
    corr_run_run_mask[.!mask] .= NaN
    hm = heatmap!(
        ax,
        reverse(corr_run_run_mask, dims = 1)',
        colormap = :vik,
        colorrange = (-1, 1),
        nan_color = :white
    )
    for i in 1:n_params
        for j in 1:i
            i_rev = n_params - i + 1
            if abs(corr_run_run_mask[i, j]) >= 0.4
                text!(
                    ax, j, i_rev,
                    text = string(round(corr_run_run_mask[i, j], digits = 2)),
                    align = (:center, :center),
                    fontsize = 6,
                    color = :white,
                )
            end
        end
    end
    Colorbar(f[1, 2], hm, label = "Correlation")
    save(joinpath(resultdir, "06-corr-prim-run-run-gaussian=$(gaussian_analysis).pdf"), f)

    f = Figure(size = (440, 360), fontsize = 11)
    # Eigenvector heatmap
    pc_labels = ["PC$i\nσ=$(round(σ_pc_run_run[i], sigdigits = 2))" for i in eachindex(λ_run_run)]
    ax = Makie.Axis(
        f[1, 1],
        aspect = DataAspect(),
        xticks = (1:n_params, param_names),
        xticklabelrotation = π / 4,
        xticklabelsize = 9,
        yticks = (1:n_params, pc_labels),
        yticklabelsize = 6,
    )
    hm2 = heatmap!(ax, V_run_run, colormap = :vik, colorrange = (-1, 1))
    for i in eachindex(λ_run_run), j in eachindex(λ_run_run)
        if abs(V_run_run[j, i]) >= 0.4
            text!(
                ax, j, i,
                text = string(round(V_run_run[j, i], digits = 2)),
                align = (:center, :center),
                fontsize = 6,
                color = :white,
            )
        end
    end
    Colorbar(f[1, 2], hm2, label = "Component weight")

    save(joinpath(resultdir, "06-PCA-decomposition-prim-run-run-gaussian=$(gaussian_analysis).pdf"), f)
    f
end
@info "Done"

# %% PCA analysis in primordial parameters
@info "PCA analysis in compressed parameters"
λ_comp, V_comp = eigen(Matrix(F_comp));
σ_pc_comp = 1.0 ./ sqrt.(abs.(λ_comp));

# λ_comp_run, V_comp_run = eigen(Matrix(F_comp_run));
# σ_pc_comp_run = 1.0 ./ sqrt.(abs.(λ_comp_run));
# corr_comp_run = corr_from_fisher(F_comp_run; F_prior = F_prior_comp_run)

# %% Plot PCA decomposition
let
    param_names = LyαTopEFT.getprettylabel.(Symbol.(last.(split.(ComponentArrays.labels(θ_comp), "."))))
    n_params = length(param_names)

    f = Figure(size = (440, 360), fontsize = 11)

    # Correlation matrix
    ax = Makie.Axis(
        f[1, 1];
        aspect = DataAspect(),
        xticks = (1:n_params, param_names),
        xticklabelrotation = 45,
        yticks = (1:n_params, reverse(param_names)),
        yticklabelsize = 9,
        xticklabelsize = 9,
    )
    mask = [i > j for i in 1:n_params, j in 1:n_params]
    corr_comp_mask = Matrix(corr_comp) .* mask
    corr_comp_mask[.!mask] .= NaN
    hm = heatmap!(
        ax,
        reverse(corr_comp_mask, dims = 1)',
        colormap = :vik,
        colorrange = (-1, 1),
        nan_color = :white
    )
    for i in 1:n_params
        for j in 1:(i - 1)
            i_rev = n_params - i + 1
            if abs(corr_comp_mask[i, j]) >= 0.3
                text!(
                    ax, j, i_rev,
                    text = string(round(corr_comp_mask[i, j], digits = 2)),
                    align = (:center, :center),
                    fontsize = 6,
                    color = :white,
                )
            end
        end
    end
    Colorbar(f[1, 2], hm, label = "Correlation")
    save(joinpath(resultdir, "06-corr-comp-gaussian=$(gaussian_analysis).pdf"), f)

    # PCA vectors
    f = Figure(size = (440, 360), fontsize = 11)
    # Eigenvector heatmap
    pc_labels = ["PC$i\nσ=$(round(σ_pc_comp[i], sigdigits = 2))" for i in eachindex(λ_comp)]
    ax = Makie.Axis(
        f[1, 1],
        aspect = DataAspect(),
        xticks = (1:n_params, param_names),
        xticklabelrotation = π / 4,
        xticklabelsize = 9,
        yticks = (1:n_params, pc_labels),
        yticklabelsize = 6,
    )
    hm2 = heatmap!(ax, V_comp, colormap = :vik, colorrange = (-1, 1))
    for i in eachindex(λ_comp), j in eachindex(λ_comp)
        if abs(V_comp[j, i]) >= 0.3
            text!(
                ax, j, i,
                text = string(round(V_comp[j, i], digits = 2)),
                align = (:center, :center),
                fontsize = 6,
                color = :white,
            )
        end
    end
    Colorbar(f[1, 2], hm2, label = "Component weight")

    save(joinpath(resultdir, "06-PCA-decomposition-comp-gaussian=$(gaussian_analysis).pdf"), f)
end
@info "Done"
