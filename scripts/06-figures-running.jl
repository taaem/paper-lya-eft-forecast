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
# Two-parameter corner plots: smaller, so the panels have about the same size as in the 4×4 plots
const CORNER2_SIZE = (0.65 * PLOT_DEFAULT_WIDTH, 0.65 * PLOT_DEFAULT_WIDTH)

corner_entry(df, label; color, fill = true, contourfcolor = color, linecolor = color, textcolor = color, linewidth = PAIRPLOT_LINEWIDTH, linestyle = :solid) =
    (; df, label, color, fill, contourfcolor, linecolor, textcolor, linewidth, linestyle)
scenario_entry(df, s, name = scenario_labels[s]; kw...) = corner_entry(df, name; color = DEFAULT_COLORS[s][:lines], contourfcolor = DEFAULT_COLORS[s][:contourf], textcolor = DEFAULT_COLORS[s][:text], kw...)


function corner_plot(
        file, vars, entries;
        size = (PLOT_DEFAULT_WIDTH, PLOT_DEFAULT_WIDTH), f = Figure(; size), gs = GridLayout(f[1, 1]),
        axis = nothing, draw_order = nothing,
        showlegend = true, legend_rows = 1:1, legend_cols = length(vars):length(vars),
        legend_kw = (;), panel = PLOT_DEFAULT_CORNER_PANEL
    )
    vars = collect(vars)
    n = length(vars)

    entries_vec = reduce(vcat, last.(entries))
    axis = something(axis, pairplot_axis(vars, (e.df for e in entries_vec)...))
    draw_order = something(draw_order, eachindex(entries_vec))

    grid = pairplot(
        gs[1:n, 1:n],
        [fills(e.df[!, vars], e.contourfcolor, sigma) for e in entries_vec[draw_order], sigma in reverse(CONTOUR_SIGMAS) if e.fill]...,
        [outlines(e.df[!, vars], e.color; sigmas = e.fill ? [2] : [1, 2], e.textcolor, e.linecolor, e.linewidth, e.linestyle) for e in entries_vec]...,
        labels = Dict(zip(vars, map(latex, vars))),
        axis = axis,
        diagaxis = (; titlelineheight = 0.9),
    )
    # don't hide ticks
    for ax in filter(x -> x isa Makie.Axis, Makie.contents(grid))
        isdiag = ax.xlabel[] == ax.ylabel[]
        ax.xticksvisible = true
        ax.yticksvisible = !isdiag
        isdiag && (ax.yminorticksvisible = false)
    end

    element(e) = e.fill ? PolyElement(color = e.contourfcolor, alpha = REFERENCE_ALPHA) : LineElement(color = e.linecolor, linestyle = e.linestyle)

    if showlegend
        Legend(
            gs[legend_rows, legend_cols], map(e -> element.(e), last.(entries)), map(e -> getproperty.(e, :label), last.(entries)), first.(entries);
            tellwidth = false, tellheight = false, framevisible = false, gridshalign = :left,
            halign = :right, valign = :top, legend_kw...,
        )
    end
    if isnothing(panel)
        colsize!.(Ref(gs), 1:n, Ref(Aspect(1, 1)))
    else
        colsize!.(Ref(gs), 1:n, Ref(Fixed(panel)))
        rowsize!.(Ref(gs), 1:n, Ref(Fixed(panel)))
    end
    if isnothing(f)
        return gs
    else
        tighten_pairplot_labels!(f)
        resize_to_layout!(f)
        save(joinpath(resultdir, file), f)
        return f
    end
end


# Workaround to make the limits on the plots agree
function pairplot_axis(vars, dfs...; nσ = 3.5, nticks = 5)
    return NamedTuple(
        v => (;
            lims = (;
                low = minimum(df -> mean(df[!, v]) - nσ * std(df[!, v]), dfs),
                high = maximum(df -> mean(df[!, v]) + nσ * std(df[!, v]), dfs),
            ),
            ticks = WilkinsonTicks(nticks),
        ) for v in vars
    )
end

# Remove some spacing for the pairplots
function tighten_pairplot_labels!(f; pad = 0)
    axs = filter(x -> x isa Makie.Axis, f.content)
    left = filter(ax -> ax.yticklabelsvisible[], axs)
    bottom = filter(ax -> ax.xticklabelsvisible[], axs)
    ys = maximum(Makie.tight_yticklabel_spacing!, left)
    xs = maximum(Makie.tight_xticklabel_spacing!, bottom)
    foreach(ax -> ax.yticklabelspace = ys + pad, left)
    foreach(ax -> ax.xticklabelspace = xs + pad, bottom)
    return f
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
    # Planck alone is the baseline (grey fill); the scenarios already include the Planck prior
    corner_plot(
        "06-pairplot-primordial-run-run.pdf", primvars,
        [
            nothing => [scenario_entry(df_planck_run_run, :reference, "Planck 2018")],
            "Planck 2018 + 1D-Lyα (mock)" => [
                scenario_entry(df_run_run_conservative, :conservative),
                scenario_entry(df_run_run_moderate, :moderate),
                scenario_entry(df_run_run_aggressive, :aggressive),
            ],
        ]
    )
end

# %% Plotting primordial parameters with running of running forecast
let
    # Current data is the baseline (fill), the forecast is compared against it
    corner_plot(
        "06-pairplot-primordial-run-run-forecast.pdf", primvars,
        [
            "Planck 2018 + 1D-Lyα (Moderate, mock)" => [
                scenario_entry(df_run_run_moderate, :moderate, L"1.0\times𝚺_\text{DESI DR1}^\text{1D‐Lyα}"),
                corner_entry(df_run_run_moderate_forecast, L"%$forecast_factor\times 𝚺_\text{DESI DR1}^\text{1D‐Lyα}"; color = DEFAULT_COLORS[:moderate][:alternative], linestyle = :dash, fill = false),
            ],
        ]
    )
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
    # Three equivalent scenarios without a reference: outlines only
    corner_plot(
        "06-pairplot-compressed.pdf", compvars,
        [
            "1D-Lyα EFT (mock)" => [
                scenario_entry(df_comp_conservative, :conservative),
                scenario_entry(df_comp_moderate, :moderate),
                scenario_entry(df_comp_agressive, :aggressive),
            ],
        ];
        legend_kw = (; margin = (0, -10, 0, -30)),
        axis = (;
            δΔ2star = (; lims = (; low = -0.21, high = 0.21)),
            δnstar = (; lims = (; low = -0.21, high = 0.21)),
        ),
    )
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
    # The DESI compressed likelihood is the reference we validate against (grey fill)
    corner_plot(
        "06-pairplot-compressed-fullrange.pdf", compvars,
        [
            nothing => [scenario_entry(df_comp_desi, :reference, "DESI DR1 (CM+26)")],
            "1D-Lyα EFT (full range, mock)" => [
                scenario_entry(df_comp_fr_conservative, :conservative),
                scenario_entry(df_comp_fr_moderate, :moderate),
                scenario_entry(df_comp_fr_aggressive, :aggressive),
                corner_entry(df_comp_fr_fix, "Fix EFT w/o flux"; color = DEFAULT_COLORS[:aggressive][:alternative]),
            ],
        ];
        legend_rows = 1:2, legend_cols = 3:3, draw_order = [2, 3, 4, 5, 1],
        legend_kw = (; tellwidth = true, halign = :center),
        axis = (;
            δΔ2star = (; lims = (; low = -0.21, high = 0.21)),
            δnstar = (; lims = (; low = -0.21, high = 0.21)),
        ),
    )
end

# %% Plotting compressed parameters for full vs restricted range
let
    # The restricted range used in the paper is the baseline, the full range is compared against it
    corner_plot(
        "06-pairplot-compressed-fullrange-comparison.pdf", compvars,
        [
            "1D-Lyα EFT (Moderate, mock)" => [
                scenario_entry(df_comp_moderate, :moderate, "Restricted range"),
                corner_entry(df_comp_fr_moderate, "Full range"; color = DEFAULT_COLORS[:moderate][:alternative], fill = false, linestyle = :dash),
            ],
        ];
        legend_cols = 3:3, legend_kw = (; tellwidth = true),
        axis = (;
            δΔ2star = (; lims = (; low = -0.21, high = 0.21)),
            δnstar = (; lims = (; low = -0.21, high = 0.21)),
        ),
    )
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
    # The full EFT analysis is the baseline, the two compressed approaches are compared against it
    f = Figure()
    corner_plot(
        "06-pairplot-primordial-compressed-comparison.pdf", (:Aₛ1e9, :nₛ, :αₛ),
        [
            nothing => [
                scenario_entry(df_run_moderate_delta, :moderate, "EFT"),
                scenario_entry(df_planck_comp_run_moderate, :compressed, L"Compressed $\{\Delta_\star^2, n_\star\}$"),
                corner_entry(df_planck_comp_curv_run_moderate, L"Compressed $\{\Delta_\star^2, n_\star, \alpha_\star\}$"; color = DEFAULT_COLORS[:compressed][:alternative], fill = false, linestyle = :dash),
            ],
        ];
        showlegend = false, draw_order = [2, 3, 1], panel = 50, f = nothing, gs = GridLayout(f[1, 1], valign = :top)
    )
    corner_plot(
        "06-pairplot-primordial-compressed-comparison.pdf", primvars,
        [
            "Planck 2018 + 1D-Lyα (Moderate, mock)" => [
                scenario_entry(df_run_run_moderate_delta, :moderate, "EFT"),
                scenario_entry(df_planck_comp_run_run_moderate, :compressed, L"Compressed $\{\Delta_\star^2, n_\star\}$"),
                corner_entry(df_planck_comp_curv_run_run_moderate, L"Compressed $\{\Delta_\star^2, n_\star, \alpha_\star\}$"; color = DEFAULT_COLORS[:compressed][:alternative], fill = false, linestyle = :dash),
            ],
        ];
        legend_cols = 3:4, legend_rows = 1:2, legend_kw = (; margin = (0, -15, 0, -35)), draw_order = [2, 3, 1], panel = 50, f = f, gs = GridLayout(f[1, 2], valign = :top)
    )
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
    f = Figure(palette = (; color = Makie.ColorSchemes.batlow10))
    ax = Makie.Axis(
        f[1, 1],
        xscale = log10, yscale = log10,
        xlabel = L"k\quad \left[h\;\mathrm{Mpc}^{-1}\right]", ylabel = L"\frac{k^3}{2\pi^2}\,P(k)",
        limits = ((1.0e-1, 1.0e2), (1.0e-1, 1.0e3)),
        yminorticks = IntervalsBetween(9),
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
    axislegend(ax, first.(ls), last.(ls), orientation = :horizontal, nbanks = 5, position = :lt)

    save(joinpath(resultdir, "06-example-ps-run-run.pdf"), f)
    f
end
