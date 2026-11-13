# %% Setup
@info "Creating figures for modified primordial power spectra..."
include("00-setup.jl")
primvars = (:Aₛ1e9, :nₛ, :αₛ, :βₛ)
compvars = (:δΔ2star, :δnstar)

# %% Read Mock
@info "Loading mock data..."
data_mock, fluxinput = load_data(:MOCK, zs, datadir = datadir);
transfer_square = CLASS.get_matter_transfer_square(collect(kslin), Aₛ, nₛ; cl = cl)
fiducial_compressed = extract_compressed_parameters(pslin, lrm)

# %% Import Fisher matrices
@info "Reading Fisher matrices and parameters from files..."
F_run_run = jldopen(joinpath(resultdir, "04-fisher-run-run.jld2"))["F"]
params_run_run = jldopen(joinpath(resultdir, "04-fisher-run-run.jld2"))["params"]
θ_run_run = ComponentVector(params_run_run)

F_run = jldopen(joinpath(resultdir, "04-fisher-run.jld2"))["F"]
params_run = jldopen(joinpath(resultdir, "04-fisher-run.jld2"))["params"]
θ_run = ComponentVector(params_run)

F_run_run_forecast = jldopen(joinpath(resultdir, "04-fisher-run-run-forecast.jld2"))["F"]
params_run_run_forecast = jldopen(joinpath(resultdir, "04-fisher-run-run-forecast.jld2"))["params"]
θ_run_run_forecast = ComponentVector(params_run_run_forecast)

F_comp = jldopen(joinpath(resultdir, "04-fisher-compressed.jld2"))["F"]
params_comp = jldopen(joinpath(resultdir, "04-fisher-compressed.jld2"))["params"]
θ_comp = ComponentVector(params_comp)

F_comp_curv = jldopen(joinpath(resultdir, "04-fisher-compressed-curvature.jld2"))["F"]
params_comp_curv = jldopen(joinpath(resultdir, "04-fisher-compressed-curvature.jld2"))["params"]
θ_comp_curv = ComponentVector(params_comp_curv)

F_comp_fr = jldopen(joinpath(resultdir, "04-fisher-compressed-fullrange.jld2"))["F"]
params_comp_fr = jldopen(joinpath(resultdir, "04-fisher-compressed-fullrange.jld2"))["params"]
θ_comp_fr = ComponentVector(params_comp_fr)

# %% Sample Planck
@info "Creating Planck samples for comparison..."
df_planck_run_run = sample_from_planck(θ_run_run, true)
df_planck_run = sample_from_planck(θ_run, false)

# %% Pairplot defaults
function series(df::DataFrame; color = :black, alpha = 1.0, label = "", linestyle = :solid, scale = 440 / 600, kwargs...)
    return PairPlots.Series(df; color = color, alpha = alpha, kwargs...) => (
        PairPlots.Contourf(alpha = alpha * 0.7, sigmas = [1, 2], bandwidth = 2),
        PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linestyle = linestyle, linewidth = 1.5),
        PairPlots.MarginDensity(bandwidth = 2, linestyle = linestyle, linewidth = 2),
        PairPlots.MarginQuantileText(nozero_formatter, fontsize = 9 / scale),
    )
end

# %% Analysis for primordial parameters
@info "Analyzing primordial parameters w/ running of running..."
# Use the scenarios and a Planck prior
F_prior_run_run_conservative = let
    prior = ComponentMatrix(zeros(size(F_run_run)), ComponentArrays.getaxes(F_run_run))
    vars = [primvars...]
    cov = Symmetric(StatsBase.cov(Matrix(df_planck_run_run[!, vars])))
    view(prior, vars, vars) .+= inv(cov)
    prior_to_fisher!(prior, prior_from_scenario(:conservative, θ_run_run))
end
F_prior_run_run_moderate = prior_to_fisher!(copy(F_prior_run_run_conservative), prior_from_scenario(:moderate, θ_run_run))
F_prior_run_run_aggressive = prior_to_fisher!(copy(F_prior_run_run_moderate), prior_from_scenario(:aggressive, θ_run_run))

F_prior_run_conservative = let
    prior = ComponentMatrix(zeros(size(F_run)), ComponentArrays.getaxes(F_run))
    vars = [primvars[1:3]...]
    cov = Symmetric(StatsBase.cov(Matrix(df_planck_run[!, vars])))
    view(prior, vars, vars) .+= inv(cov)
    prior_to_fisher!(prior, prior_from_scenario(:conservative, θ_run))
end
F_prior_run_moderate = prior_to_fisher!(copy(F_prior_run_conservative), prior_from_scenario(:moderate, θ_run))

# Sample from the Fisher matrix for each scenario for the plotting
df_run_run_conservative = sample_from_fisher(θ_run_run, F_run_run; F_prior = F_prior_run_run_conservative, vars = primvars)
df_run_run_moderate = sample_from_fisher(θ_run_run, F_run_run; F_prior = F_prior_run_run_moderate, vars = primvars)
df_run_run_aggressive = sample_from_fisher(θ_run_run, F_run_run; F_prior = F_prior_run_run_aggressive, vars = primvars)

df_run_conservative = sample_from_fisher(θ_run, F_run; F_prior = F_prior_run_conservative, vars = primvars[1:3])
df_run_moderate = sample_from_fisher(θ_run, F_run; F_prior = F_prior_run_moderate, vars = primvars[1:3])

# Also sample from the forecast Fisher matrix for the moderate scenario using the same prior as for the moderate scenario before for the plotting
df_run_run_moderate_forecast = sample_from_fisher(θ_run_run, F_run_run_forecast; F_prior = F_prior_run_run_moderate, vars = primvars)

# %% Plotting primordial parameters with running of running
let
    scale = 440 / 600
    f = Figure(size = 0.9 .* (440 / scale, 470 / scale); fontsize = 11 / scale, linewidth = 1)

    gs = GridLayout(f[1, 1])

    pairplot(
        gs[1:length(primvars), 1:length(primvars)],
        PairPlots.Series(df_planck_run_run[!, [primvars...]]; color = scenario_attrs[:planck][:color])
            => (PairPlots.MarginQuantileText(nozero_formatter, fontsize = 9 / scale),),
        series(df_run_run_conservative[!, [primvars...]]; color = scenario_attrs[:conservative][:color], linestyle = scenario_attrs[:conservative][:linestyle]),
        series(df_run_run_moderate[!, [primvars...]]; color = scenario_attrs[:moderate][:color], linestyle = scenario_attrs[:moderate][:linestyle]),
        series(df_run_run_aggressive[!, [primvars...]]; color = scenario_attrs[:aggressive][:color], linestyle = scenario_attrs[:aggressive][:linestyle]),
        PairPlots.Series(df_planck_run_run[!, [primvars...]]; color = scenario_attrs[:planck][:color])
            => (PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linestyle = scenario_attrs[:planck][:linestyle], linewidth = 1.5),),
        labels = Dict(zip(primvars, map(latex, primvars))),
        bodyaxis = (xgridvisible = true, ygridvisible = true),
        diagaxis = (xgridvisible = true, ygridvisible = true)
    )
    Legend(
        gs[1, length(primvars)],
        [[LineElement(; scenario_attrs[:planck]..., linewidth = 2)], [LineElement(; scenario_attrs[scenario]..., linewidth = 2) for scenario in keys(scenarios)]],
        [["Planck only"], [scenario_labels[scenario] for scenario in keys(scenarios)]], [nothing, "Scenarios"];
        tellwidth = false, tellheight = false, framevisible = false,
    )
    colsize!.(Ref(gs), 1:4, Ref(Aspect(1, 1)))
    save(joinpath(resultdir, "06-pairplot-primordial-run-run.pdf"), f)
end

# %% Plotting primordial parameters with running of running forecast
let
    scale = 440 / 600
    f = Figure(size = (440 / scale, 440 / scale); fontsize = 11 / scale, linewidth = 1)

    gs = GridLayout(f[1, 1])

    pairplot(
        gs[1:length(primvars), 1:length(primvars)],
        series(df_run_run_moderate[!, [primvars...]]; color = scenario_attrs[:moderate][:color], linestyle = scenario_attrs[:moderate][:linestyle]),
        series(df_run_run_moderate_forecast[!, [primvars...]]; color = scenario_attrs[:forecast][:color]),
        labels = Dict(zip(primvars, map(latex, primvars))),
        bodyaxis = (xgridvisible = true, ygridvisible = true),
        diagaxis = (xgridvisible = true, ygridvisible = true)
    )
    Legend(
        gs[1:3, length(primvars)],
        [[LineElement(; color = scenario_attrs[:moderate][:color], linewidth = 2), LineElement(; color = scenario_attrs[:forecast][:color], linewidth = 2)]],
        [[L"𝚺_\mathrm{DESI}", L"%$forecast_factor\times 𝚺_\mathrm{DESI}"]], ["EFT (Moderate)"];
        tellwidth = false, tellheight = false, framevisible = false,
    )
    colsize!.(Ref(gs), 1:length(primvars), Ref(Aspect(1, 1)))
    save(joinpath(resultdir, "06-pairplot-primordial-run-run-forecast.pdf"), f)
end

# %% Analysis for compressed parameters
@info "Analyzing compressed parameters"

default_prior_comp = merge(default_prior(), default_prior_compressed[compvars])
bounds_comp = map(d -> (d.a, d.b), default_prior_comp)
# Use the scenarios and no other external priors
F_prior_comp_conservative = prior_to_fisher!(ComponentMatrix(zeros(size(F_comp)), ComponentArrays.getaxes(F_comp)), prior_from_scenario(:conservative, θ_comp))
F_prior_comp_moderate = prior_to_fisher!(ComponentMatrix(zeros(size(F_comp)), ComponentArrays.getaxes(F_comp)), prior_from_scenario(:moderate, θ_comp))
F_prior_comp_agressive = prior_to_fisher!(ComponentMatrix(zeros(size(F_comp)), ComponentArrays.getaxes(F_comp)), prior_from_scenario(:aggressive, θ_comp))
# Sample from the Fisher matrix for each scenario for the plotting
df_comp_conservative = sample_from_fisher(θ_comp, F_comp; F_prior = F_prior_comp_conservative, vars = keys(θ_comp), bounds = bounds_comp)
df_comp_moderate = sample_from_fisher(θ_comp, F_comp; F_prior = F_prior_comp_moderate, vars = keys(θ_comp), bounds = bounds_comp)
df_comp_agressive = sample_from_fisher(θ_comp, F_comp; F_prior = F_prior_comp_agressive, vars = keys(θ_comp), bounds = bounds_comp)

# %% Plotting compressed parameters
let
    scale = 440 / 600
    f = Figure(size = (440 / scale, 440 / scale); fontsize = 11 / scale, linewidth = 1)

    gs = GridLayout(f[1, 1])

    pairplot(
        gs[1:length(compvars), 1:length(compvars)],
        series(df_comp_conservative[!, [compvars...]]; color = scenario_attrs[:conservative][:color], linestyle = scenario_attrs[:conservative][:linestyle]),
        series(df_comp_moderate[!, [compvars...]]; color = scenario_attrs[:moderate][:color], linestyle = scenario_attrs[:moderate][:linestyle]),
        series(df_comp_agressive[!, [compvars...]]; color = scenario_attrs[:aggressive][:color], linestyle = scenario_attrs[:aggressive][:linestyle]),
        labels = Dict(zip(compvars, map(latex, compvars))),
        axis = (;
            δΔ2star = (; lims = (; low = -0.2, high = 0.2)),
            δnstar = (; lims = (; low = -0.2, high = 0.2)),
        ),
        bodyaxis = (xgridvisible = true, ygridvisible = true),
        diagaxis = (xgridvisible = true, ygridvisible = true)
    )
    Legend(
        gs[1, length(compvars)],
        [[LineElement(; scenario_attrs[scenario]..., linewidth = 2) for scenario in keys(scenarios)]],
        [[scenario_labels[scenario] for scenario in keys(scenarios)]], ["Scenarios"];
        tellwidth = false, tellheight = false, framevisible = false,
    )
    save(joinpath(resultdir, "06-pairplot-compressed.pdf"), f; pt_per_unit = scale)
end

# %% Analysis for compressed parameters for full DESI range of data
@info "Analyzing compressed parameters for full DESI range of data"
# Load and sample from DESI as reference
df_comp_desi = DataFrame(
    rand(MvNormal(Vector(θ_comp[(:δΔ2star, :δnstar)]), get_DESI_compressed_covariance()), 100_000)',
    ComponentArrays.labels(θ_comp[(:δΔ2star, :δnstar)])
)

F_prior_comp_fr_conservative = prior_to_fisher!(ComponentMatrix(zeros(size(F_comp_fr)), ComponentArrays.getaxes(F_comp_fr)), prior_from_scenario(:conservative, params_comp))
F_prior_comp_fr_moderate = prior_to_fisher!(ComponentMatrix(zeros(size(F_comp_fr)), ComponentArrays.getaxes(F_comp_fr)), prior_from_scenario(:moderate, params_comp))
F_prior_comp_fr_aggressive = prior_to_fisher!(ComponentMatrix(zeros(size(F_comp_fr)), ComponentArrays.getaxes(F_comp_fr)), prior_from_scenario(:aggressive, params_comp))
vars_wo_fix = keys(θ_comp_fr) |> filter(vn -> !(vn in (:α_β, :γ_β, :α_ct, :γ_ct)))

# Sample from the Fisher matrix for each scenario for the plotting
df_comp_fr_conservative = sample_from_fisher(θ_comp_fr, F_comp_fr; F_prior = F_prior_comp_fr_conservative, vars = keys(θ_comp_fr), bounds = bounds_comp)
df_comp_fr_moderate = sample_from_fisher(θ_comp_fr, F_comp_fr; F_prior = F_prior_comp_fr_moderate, vars = keys(θ_comp_fr), bounds = bounds_comp)
df_comp_fr_aggressive = sample_from_fisher(θ_comp_fr, F_comp_fr; F_prior = F_prior_comp_fr_aggressive, vars = keys(θ_comp_fr), bounds = bounds_comp)
df_comp_fr_fix = sample_from_fisher(θ_comp_fr[vars_wo_fix], F_comp_fr[vars_wo_fix, vars_wo_fix]; F_prior = F_prior_comp_fr_aggressive[vars_wo_fix, vars_wo_fix], vars = vars_wo_fix, bounds = bounds_comp[vars_wo_fix])

# %% Plotting compressed parameters for full DESI range of data
let
    scale = 440 / 600
    f = Figure(size = (440 / scale, 310 / scale); fontsize = 11 / scale, linewidth = 1)

    gs = GridLayout(f[1, 1])

    pairplot(
        gs[1:length(compvars), 1:length(compvars)],
        series(df_comp_fr_conservative[!, [compvars...]]; color = scenario_attrs[:conservative][:color], linestyle = scenario_attrs[:conservative][:linestyle]),
        series(df_comp_fr_moderate[!, [compvars...]]; color = scenario_attrs[:moderate][:color], linestyle = scenario_attrs[:moderate][:linestyle]),
        series(df_comp_fr_aggressive[!, [compvars...]]; color = scenario_attrs[:aggressive][:color], linestyle = scenario_attrs[:aggressive][:linestyle]),
        series(df_comp_fr_fix[!, [compvars...]]; color = Makie.ColorSchemes.batlowS[2], linestyle = :solid),
        PairPlots.Series(df_comp_desi[!, [compvars...]]; color = :red) => (PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, linewidth = 2, linestyle = :dot), PairPlots.MarginDensity(bandwidth = 2, linewidth = 2, linestyle = :dot)),
        labels = Dict(zip(compvars, map(latex, compvars))),
        axis = (;
            δΔ2star = (; lims = (; low = -0.2, high = 0.2)),
            δnstar = (; lims = (; low = -0.2, high = 0.2)),
        ),
        bodyaxis = (xgridvisible = true, ygridvisible = true),
        diagaxis = (xgridvisible = true, ygridvisible = true)
    )
    Legend(
        gs[1:2, length(compvars) + 1],
        [[LineElement(; color = :red, linewidth = 2, linestyle = :dot), LineElement(; color = Makie.ColorSchemes.batlowS[2], linewidth = 2)], [LineElement(; scenario_attrs[scenario]..., linewidth = 2) for scenario in keys(scenarios)]],
        [["DESI (Chaves-Montero+26)", "Fix EFT w/o flux"], [scenario_labels[scenario] for scenario in keys(scenarios)]], [nothing, "Scenarios"];
        tellwidth = true, tellheight = false,
        # padding = (0.0f0, 0.0f0, 0.0f0, -20.0f0),
        position = :ct, framevisible = false #, groupgap = 0, titlegap = 0
    )
    colsize!.(Ref(gs), 1:2, Ref(Aspect(1, 1)))
    save(joinpath(resultdir, "06-pairplot-compressed-fullrange.pdf"), f; pt_per_unit = scale)
end

# %% Plotting compressed parameters for full vs restricted range
let
    scale = 440 / 600
    f = Figure(size = 0.9 .* (440 / scale, 320 / scale); fontsize = 11 / scale, linewidth = 1)

    gs = GridLayout(f[1, 1])

    pairplot(
        gs[1:length(compvars), 1:length(compvars)],
        series(df_comp_moderate[!, [compvars...]]; color = scenario_attrs[:moderate][:color]),
        series(df_comp_fr_moderate[!, [compvars...]]; color = Makie.ColorSchemes.batlowS[4]),
        labels = Dict(zip(compvars, map(latex, compvars))),
        axis = (;
            δΔ2star = (; lims = (; low = -0.2, high = 0.2)),
            δnstar = (; lims = (; low = -0.2, high = 0.2)),
        ),
        bodyaxis = (xgridvisible = true, ygridvisible = true),
        diagaxis = (xgridvisible = true, ygridvisible = true)
    )
    Legend(
        gs[1:2, 3],
        [[LineElement(; color = scenario_attrs[:moderate][:color], linewidth = 2), LineElement(; color = Makie.ColorSchemes.batlowS[4], linewidth = 2)]],
        [["Restricted", "Full range"]], ["EFT (Moderate)"];
        tellwidth = true, tellheight = false, framevisible = false,
    )
    colsize!.(Ref(gs), 1:2, Ref(Aspect(1, 1)))
    save(joinpath(resultdir, "06-pairplot-compressed-fullrange-comparison.pdf"), f; pt_per_unit = scale)
end

# %% Analysis in primordial parameters using the compressed parameter approach
@info "Comparing the compressed parameter approach with the primordial parameter approach..."
df_planck_comp_run_run_moderate = let
    cov = ComponentMatrix(
        Symmetric(inv(F_comp + prior_to_fisher!(zero(F_comp), prior_from_scenario(:moderate, θ_comp)))),
        ComponentArrays.getaxes(F_comp)
    )[compvars, compvars]
    # Resample the Planck posterior in the compressed parameter space to compare with the EFT posterior in the compressed parameter space
    importance_resampling(
        compressed_parameters_for_planck(df_planck_run_run, lrm, transfer_square, fiducial_compressed, cov);
        n = 8_000
    )
end

df_planck_comp_curv_run_run_moderate = let
    cov = ComponentMatrix(
        Symmetric(inv(F_comp_curv + prior_to_fisher!(zero(F_comp_curv), prior_from_scenario(:moderate, θ_comp_curv)))),
        ComponentArrays.getaxes(F_comp_curv)
    )[[compvars..., :δαstar], [compvars..., :δαstar]]
    # Resample the Planck posterior in the compressed parameter space to compare with the EFT posterior in the compressed parameter space
    importance_resampling(
        compressed_parameters_for_planck(df_planck_run_run, lrm, transfer_square, fiducial_compressed, cov; curvature = true);
        n = 8_000
    )
end

df_planck_comp_run_moderate = let
    cov = ComponentMatrix(
        Symmetric(inv(F_comp + prior_to_fisher!(zero(F_comp), prior_from_scenario(:moderate, θ_comp)))),
        ComponentArrays.getaxes(F_comp)
    )[compvars, compvars]
    # Resample the Planck posterior in the compressed parameter space to compare with the EFT posterior in the compressed parameter space
    importance_resampling(
        compressed_parameters_for_planck(df_planck_run, lrm, transfer_square, fiducial_compressed, cov; runrun = false);
        n = 8_000
    )
end

df_planck_comp_curv_run_moderate = let
    cov = ComponentMatrix(
        Symmetric(inv(F_comp_curv + prior_to_fisher!(zero(F_comp_curv), prior_from_scenario(:moderate, θ_comp_curv)))),
        ComponentArrays.getaxes(F_comp_curv)
    )[[compvars..., :δαstar], [compvars..., :δαstar]]
    # Resample the Planck posterior in the compressed parameter space to compare with the EFT posterior in the compressed parameter space
    importance_resampling(
        compressed_parameters_for_planck(df_planck_run, lrm, transfer_square, fiducial_compressed, cov; runrun = false, curvature = true);
        n = 8_000
    )
end

# Shift values of primordial distribution so it aligns with the mock, note that therefore the contours do _not_ resemble the ones in the original paper
df_run_run_moderate_delta = copy(df_run_run_moderate)
df_run_moderate_delta = copy(df_run_moderate)
# for var in primvars
#     mean_var = mean(df_planck_comp_run_run_moderate[!, var])
#     global df_planck_comp_run_run_moderate = DataFrames.select(df_planck_comp_run_run_moderate, :, var => ByRow((v) -> v - mean_var) => var)
#     mean_var = mean(df_run_run_moderate_delta[!, var])
#     global df_run_run_moderate_delta = DataFrames.select(df_run_run_moderate_delta, :, var => ByRow((v) -> v - mean_var) => var)
#     mean_var = mean(df_planck_comp_curv_run_run_moderate[!, var])
#     global df_planck_comp_curv_run_run_moderate = DataFrames.select(df_planck_comp_curv_run_run_moderate, :, var => ByRow((v) -> v - mean_var) => var)
#     if var == :βₛ
#         continue
#     end
#     mean_var = mean(df_planck_comp_run_moderate[!, var])
#     global df_planck_comp_run_moderate = DataFrames.select(df_planck_comp_run_moderate, :, var => ByRow((v) -> v - mean_var) => var)
#     mean_var = mean(df_run_moderate_delta[!, var])
#     global df_run_moderate_delta = DataFrames.select(df_run_moderate_delta, :, var => ByRow((v) -> v - mean_var) => var)
#     mean_var = mean(df_planck_comp_curv_run_moderate[!, var])
#     global df_planck_comp_curv_run_moderate = DataFrames.select(df_planck_comp_curv_run_moderate, :, var => ByRow((v) -> v - mean_var) => var)
# end

let
    scale = 440 / 600
    f = Figure(size = (440 / scale, 440 / scale); fontsize = 11 / scale, linewidth = 1)

    gs = GridLayout(f[1, 1])

    pairplot(
        gs[1:length(primvars), 1:length(primvars)],
        series(df_planck_comp_run_run_moderate[!, [primvars...]]; color = :darkmagenta),
        series(df_planck_comp_curv_run_run_moderate[!, [primvars...]]; color = :forestgreen),
        series(df_run_run_moderate_delta[!, [primvars...]]; color = scenario_attrs[:moderate][:color], linestyle = scenario_attrs[:moderate][:linestyle]),
        labels = Dict(zip(primvars, map(latex, primvars))),
        bodyaxis = (xgridvisible = true, ygridvisible = true),
        diagaxis = (xgridvisible = true, ygridvisible = true)
    )
    Legend(
        gs[1, 3:4],
        [LineElement(; scenario_attrs[:moderate]..., linewidth = 2), LineElement(; color = :darkmagenta, linewidth = 2), LineElement(; color = :forestgreen, linewidth = 2)],
        ["EFT", L"Compressed $\{\Delta_\star^2, n_\star\}$", L"Compressed $\{\Delta_\star^2, n_\star, \alpha_\star\}$"];
        tellwidth = false, tellheight = false, position = :ct, framevisible = false, groupgap = 0,
    )
    colsize!.(Ref(gs), 1:4, Ref(Aspect(1, 1)))
    save(joinpath(resultdir, "06-pairplot-primordial-compressed-comparison.pdf"), f; pt_per_unit = scale)
    f
end

let
    scale = 440 / 600
    f = Figure(size = (440 / scale, 440 / scale); fontsize = 11 / scale, linewidth = 1)

    gs = GridLayout(f[1, 1])
    vars = [:Aₛ1e9, :nₛ, :αₛ]

    pairplot(
        gs[1:length(vars), 1:length(vars)],
        series(df_planck_comp_run_moderate[!, vars]; color = :darkmagenta),
        series(df_planck_comp_curv_run_moderate[!, vars]; color = :forestgreen),
        series(df_run_moderate_delta[!, vars]; color = scenario_attrs[:moderate][:color], linestyle = scenario_attrs[:moderate][:linestyle]),
        labels = Dict(zip(vars, map(latex, vars))),
        bodyaxis = (xgridvisible = true, ygridvisible = true),
        diagaxis = (xgridvisible = true, ygridvisible = true)
    )
    Legend(
        gs[1, 2:3],
        [LineElement(; scenario_attrs[:moderate]..., linewidth = 2), LineElement(; color = :darkmagenta, linewidth = 2), LineElement(; color = :forestgreen, linewidth = 2)],
        ["EFT", L"Compressed $\{\Delta_\star^2, n_\star\}$", L"Compressed $\{\Delta_\star^2, n_\star, \alpha_\star\}$"];
        tellwidth = false, tellheight = false, position = :ct, framevisible = false, groupgap = 0, valign = :top
    )
    colsize!.(Ref(gs), 1:3, Ref(Aspect(1, 1)))
    save(joinpath(resultdir, "06-pairplot-primordial-compressed-comparison-running-only.pdf"), f; pt_per_unit = scale)
    f
end
# %% PCA analysis in primordial parameters with running of running
@info "PCA analysis in primordial parameters with running of running"
plot_corr_and_pca(joinpath(resultdir, "06-run-run"), F_run_run; idx_split = 4)

# %% PCA analysis in primordial parameters
@info "PCA analysis in compressed parameters"
plot_corr_and_pca(joinpath(resultdir, "06-compressed"), F_comp; idx_split = 2)

# %% Example linear power spectra plot
@info "Plotting example linear power spectra for different αₛ and βₛ values..."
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

    samples = df_run_run_conservative[1:9, :]
    ls = map(eachrow(sort!(samples, [:αₛ]))) do i
        lines!(
                ax,
                kslin,
                kslin .^ 3 ./ (2 * π^2) .* lin𝐏_ΛαβCDM.(Ref(transfer_square), kslin, Aₛ, nₛ, i[:αₛ], i[:βₛ]);
                linewidth = 1.5
            ), L" \alpha_\mathrm{s} = %$(@sprintf(\"%+1.3f\",i[:αₛ])),\; \beta_\mathrm{s} = %$(@sprintf(\"%+1.3f\",i[:βₛ]))"
    end
    axislegend(ax, first.(ls), last.(ls), orientation = :horizontal, nbanks = 3, labelsize = 7, rowgap = 0, colgap = 3, position = :rt)

    save(joinpath(resultdir, "06-example-ps-run-run.pdf"), f)
    f
end
