# %% Setup
include("00-setup.jl")

c1 = Makie.wong_colors()[1]
c2 = Makie.wong_colors()[6];
c3 = Makie.wong_colors()[3];

zs = [2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.2]

data_mock, _, bias_nt, metals_nt, hcd_nt = load_data(:MOCK, zs, datadir = datadir);

# %% Import Fisher matrices
# Aₛ nₛ
params_nt = (; Aₛ1e9 = Aₛ * 1.0e9, nₛ = nₛ, nuissance = merge(metals_nt, hcd_nt), bias = bias_nt)
θ = ComponentArray(params_nt)
# Aₛ nₛ αₛ
params_run_nt = (; Aₛ1e9 = Aₛ * 1.0e9, nₛ = nₛ, αₛ = αₛ, nuissance = merge(metals_nt, hcd_nt), bias = bias_nt)
θ_run = ComponentArray(params_run_nt)
# Δ²star nstar
params_comp_nt = (; δΔ2star = 0.0, δnstar = 0.0, nuissance = merge(metals_nt, hcd_nt), bias = bias_nt)
θ_comp = ComponentArray(params_comp_nt)
# Δ²star nstar αstar
params_comp_run_nt = (; δΔ2star = 0.0, δnstar = 0.0, δαstar = 0.0, nuissance = merge(metals_nt, hcd_nt), bias = bias_nt)
θ_comp_run = ComponentArray(params_comp_run_nt)

# Load the FIMs
F = jldopen(joinpath(resultdir, "FIM-Asns.jld2"))["FIM"]
F_run = jldopen(joinpath(resultdir, "FIM-Asnsαs.jld2"))["FIM"]
F_comp = jldopen(joinpath(resultdir, "FIM-Δ2starnstar.jld2"))["FIM"]
F_comp_run = jldopen(joinpath(resultdir, "FIM-Δ2starnstarαstar.jld2"))["FIM"]

@info "Read FIMs from files"

# %% Analysis for primordial parameters
@info "Analyzing primordial parameters"
# Priors 10%
prior = ComponentVector(zeros(length(θ)), ComponentArrays.getaxes(θ))
prior[:bias] += 1 ./ abs.(θ[:bias] .* 0.1) .^ 2
prior[:nuissance] += 1 ./ abs.(θ[:nuissance] .* 0.1) .^ 2
F_prior = diagm(prior)

prior_run = ComponentVector(zeros(length(θ_run)), ComponentArrays.getaxes(θ_run))
prior_run[:bias] += 1 ./ abs.(θ_run[:bias] .* 0.1) .^ 2
prior_run[:nuissance] += 1 ./ abs.(θ_run[:nuissance] .* 0.1) .^ 2
# prior_run[:αₛ] = 1 ./ abs.(0.1).^2 # TODO: Planck prior on αₛ?
F_prior_run = diagm(prior_run)

df = sample_from_fisher(θ, F; F_prior = F_prior, vars = (:Aₛ1e9, :nₛ))
df_run = sample_from_fisher(θ_run, F_run; F_prior = F_prior_run, vars = (:Aₛ1e9, :nₛ, :αₛ))

@info "Sampled from Fisher matrix"

# %% Plotting primordial parameters
# let
#     f = pairplot(
#         PairPlots.Series(df_prior[!, [:Aₛ1e9, :nₛ]], label = L"A_\mathrm{s}, n_\mathrm{s}", color = c1)
#             => (PairPlots.Contourf(alpha = 0.75, sigmas = [1, 2], bandwidth = 2), PairPlots.MarginDensity(bandwidth = 2), PairPlots.MarginQuantileText()),
#         PairPlots.Series(df_running_prior[!, [:Aₛ1e9, :nₛ, :αₛ]], label = L"+ \alpha_\mathrm{s}", color = c2)
#             => (PairPlots.Contour(sigmas = [1, 2], bandwidth = 2), PairPlots.MarginDensity(bandwidth = 2), PairPlots.MarginQuantileText()),
#         labels = Dict(
#             :Aₛ1e9 => L"A_\mathrm{s} \cdot 10^9",
#             :nₛ => L"n_\mathrm{s}",
#             :αₛ => L"\alpha_\mathrm{s}",
#         ),
#         bodyaxis = (xgridvisible = true, ygridvisible = true),
#         diagaxis = (xgridvisible = true, ygridvisible = true)
#     )
#     save(joinpath(resultdir, "06-pairplot-Asnsαₛ.pdf"), f)
#     f
# end

# %% Analysis for compressed parameters

@info "Analyzing compressed parameters"
# Priors 10%
prior_comp = ComponentVector(zeros(length(θ_comp)), ComponentArrays.getaxes(θ_comp))
prior_comp[:bias] += 1 ./ abs.(θ_comp[:bias] .* 0.1) .^ 2
prior_comp[:nuissance] += 1 ./ abs.(θ_comp[:nuissance] .* 0.1) .^ 2
F_prior_comp = diagm(prior_comp)

prior_comp_run = ComponentVector(zeros(length(θ_comp_run)), ComponentArrays.getaxes(θ_comp_run))
prior_comp_run[:bias] += 1 ./ abs.(θ_comp_run[:bias] .* 0.1) .^ 2
prior_comp_run[:nuissance] += 1 ./ abs.(θ_comp_run[:nuissance] .* 0.1) .^ 2
# prior_running[:αₛ] = 1 ./ abs.(0.1).^2 # TODO: Planck prior on αₛ?
F_prior_comp_run = diagm(prior_comp_run)

df_comp = sample_from_fisher(θ_comp, F_comp; F_prior = F_prior_comp, vars = (:δΔ2star, :δnstar))
df_comp_run = sample_from_fisher(θ_comp_run, F_comp_run; F_prior = F_prior_comp_run, vars = (:δΔ2star, :δnstar, :δαstar))
@info "Sampled from Fisher matrix"

# %% Plotting compressed parameters
# let
#     f = pairplot(
#         PairPlots.Series(df_prior[!, [:δΔ2star, :δnstar]], label = L"A_\mathrm{s}, n_\mathrm{s}", color = c1)
#             => (PairPlots.Contourf(alpha = 0.75, sigmas = [1, 2], bandwidth = 2), PairPlots.MarginDensity(bandwidth = 2), PairPlots.MarginQuantileText()),
#         PairPlots.Series(df_running_prior[!, [:δΔ2star, :δnstar, :δαstar]], label = L"+ \alpha_\mathrm{s}", color = c2)
#             => (PairPlots.Contour(sigmas = [1, 2], bandwidth = 2), PairPlots.MarginDensity(bandwidth = 2), PairPlots.MarginQuantileText()),
#         labels = Dict(
#             :δΔ2star => L"\delta \Delta_2 \star",
#             :δnstar => L"\delta n_\star",
#             :δαstar => L"\delta \alpha_\star",
#         ),
#         bodyaxis = (xgridvisible = true, ygridvisible = true),
#         diagaxis = (xgridvisible = true, ygridvisible = true)
#     )
#     save(joinpath(resultdir, "06-pairplot-δΔ2starδnstarδαstar.pdf"), f)
#     f
# end

# %% Load Planck samples
@info "Loading Planck samples..."
planck_samples = load(joinpath(resultdir, "04-planck-samples.jld2"))["samples"]
@info "Planck samples loaded"

# %% Create combined plot
@info "Creating combined plot..."
let
    scale = 440 / 600
    f = Figure(size = (440 / scale, 440 / scale); fontsize = 11 / scale, linewidth = 1)

    gs = GridLayout(f[1, 1])

    pairplot(
        gs[2:4, 1:3],
        df[!, [:Aₛ1e9, :nₛ]] => (PairPlots.Contourf(alpha = 0.75, sigmas = [1, 2], bandwidth = 2, color = c1), PairPlots.MarginDensity(bandwidth = 2, color = c1)),
        df_run[!, [:Aₛ1e9, :nₛ, :αₛ]] => (PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, color = c2), PairPlots.MarginDensity(bandwidth = 2, color = c2)),
        planck_samples[!, [:Aₛ1e9, :nₛ, :αₛ]] => (PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, color = c3), PairPlots.MarginDensity(bandwidth = 2, color = c3)),
        labels = Dict(
            :Aₛ1e9 => L"A_\mathrm{s} \cdot 10^9",
            :nₛ => L"n_\mathrm{s}",
            :αₛ => L"\alpha_\mathrm{s}",
        ),
        bodyaxis = (xgridvisible = true, ygridvisible = true, xticklabelsize = 9 / scale, yticklabelsize = 9 / scale),
        diagaxis = (xgridvisible = true, ygridvisible = true, xticklabelsize = 9 / scale, yticklabelsize = 9 / scale);
        bottomleft = true, topright = false
    )

    pairplot(
        gs[1:3, 2:4],
        df_comp[!, [:δΔ2star, :δnstar]] => (PairPlots.Contourf(alpha = 0.75, sigmas = [1, 2], bandwidth = 2, color = c1), PairPlots.MarginDensity(bandwidth = 2, color = c1)),
        df_comp_run[!, [:δΔ2star, :δnstar, :δαstar]] => (PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, color = c2), PairPlots.MarginDensity(bandwidth = 2, color = c2)),
        planck_samples[!, [:δΔ2star, :δnstar, :δαstar]] => (PairPlots.Contour(sigmas = [1, 2], bandwidth = 2, color = c3), PairPlots.MarginDensity(bandwidth = 2, color = c3)),
        labels = Dict(
            :δΔ2star => L"\Delta\left(\Delta^2_\star\right)",
            :δnstar => L"\Delta n_\star",
            :δαstar => L"\Delta\alpha_\star",
        ),
        bodyaxis = (xgridvisible = true, ygridvisible = true, xticklabelsize = 9 / scale, yticklabelsize = 9 / scale),
        diagaxis = (xgridvisible = true, ygridvisible = true, xticklabelsize = 9 / scale, yticklabelsize = 9 / scale, yticksvisible = false, yticklabelsvisible = false, ylabelvisible = false);
        bottomleft = false, topright = true
    )

    Legend(
        gs[4, 4],
        [LineElement(color = c1), LineElement(color = c2), LineElement(color = c3)],
        [L"A_\mathrm{s}, n_\mathrm{s}", L"+ \alpha_\mathrm{s}", "Planck 2018"],
        tellwidth = false,
        tellheight = false,
        framevisible = false,
    )

    save("results/06-pairplot-combined.pdf", f; pt_per_unit = scale)
    f
end
@info "Done"

# %% PCA analysis in primordial parameters
@info "PCA analysis in primordial parameters"
λ, V = eigen(Matrix(F));
σ_pc = 1.0 ./ sqrt.(abs.(λ));
λ_run, V_run = eigen(Matrix(F_run));
σ_pc_run = 1.0 ./ sqrt.(abs.(λ_run));

# %% Plot PCA decomposition
let
    f = Figure(size = (440, 350), fontsize = 11)
    # Eigenvector heatmap
    pc_labels = ["PC$i\nσ=$(round(σ_pc[i], sigdigits = 2))" for i in eachindex(λ)]
    param_names = LyαTopEFT.getprettylabel.(Symbol.(last.(split.(ComponentArrays.labels(θ), "."))))
    n_params = length(λ)
    ax = Makie.Axis(
        f[1, 1],
        aspect = DataAspect(),
        xticks = (1:n_params, param_names),
        xticklabelrotation = π / 4,
        xticklabelsize = 9,
        yticks = (1:n_params, pc_labels),
        yticklabelsize = 6,
    )
    hm2 = heatmap!(ax, V, colormap = :vik, colorrange = (-1, 1))
    for i in eachindex(λ), j in eachindex(λ)
        if abs(V[j, i]) >= 0.3
            text!(
                ax, j, i,
                text = string(round(V[j, i], digits = 2)),
                align = (:center, :center),
                fontsize = 6,
                color = :white,
            )
        end
    end
    Colorbar(f[1, 2], hm2, label = "Component weight")

    save("results/06-PCA-decomposition-Asns.pdf", f)
    f
end
@info "Done"


# %% PCA analysis in primordial parameters
@info "PCA analysis in compressed parameters"
λ_comp, V_comp = eigen(Matrix(F_comp));
σ_pc_comp = 1.0 ./ sqrt.(abs.(λ_comp));

λ_comp_run, V_comp_run = eigen(Matrix(F_comp_run));
σ_pc_comp_run = 1.0 ./ sqrt.(abs.(λ_comp_run));
corr_comp_run = corr_from_fisher(F_comp_run; F_prior = F_prior_comp_run)

# %% Plot PCA decomposition
let
    param_names = LyαTopEFT.getprettylabel.(Symbol.(last.(split.(ComponentArrays.labels(θ_comp_run), "."))))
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
    corr_comp_run_mask = Matrix(corr_comp_run) .* mask
    corr_comp_run_mask[.!mask] .= NaN
    hm = heatmap!(
        ax,
        reverse(corr_comp_run_mask, dims = 1)',
        colormap = :vik, # Closest color to the vermillion <-> blue palette
        colorrange = (-1, 1),
        nan_color = :white
    )
    for i in 1:n_params
        for j in 1:(i - 1)
            i_rev = n_params - i + 1
            if abs(corr_comp_run_mask[i, j]) >= 0.3
                text!(
                    ax, j, i_rev,
                    text = string(round(corr_comp_run_mask[i, j], digits = 2)),
                    align = (:center, :center),
                    fontsize = 6,
                    color = :white,
                )
            end
        end
    end
    Colorbar(f[1, 2], hm, label = "Correlation")
    save(joinpath(resultdir, "06-corr-δΔ2starδnstarδαstar.pdf"), f)

    # PCA vectors
    f = Figure(size = (440, 360), fontsize = 11)
    # Eigenvector heatmap
    pc_labels = ["PC$i\nσ=$(round(σ_pc_comp_run[i], sigdigits = 2))" for i in eachindex(λ_comp_run)]
    ax = Makie.Axis(
        f[1, 1],
        aspect = DataAspect(),
        xticks = (1:n_params, param_names),
        xticklabelrotation = π / 4,
        xticklabelsize = 9,
        yticks = (1:n_params, pc_labels),
        yticklabelsize = 6,
    )
    hm2 = heatmap!(ax, V_comp_run, colormap = :vik, colorrange = (-1, 1))
    for i in eachindex(λ_comp_run), j in eachindex(λ_comp_run)
        if abs(V_comp_run[j, i]) >= 0.3
            text!(
                ax, j, i,
                text = string(round(V_comp_run[j, i], digits = 2)),
                align = (:center, :center),
                fontsize = 6,
                color = :white,
            )
        end
    end
    Colorbar(f[1, 2], hm2, label = "Component weight")

    save("results/06-PCA-decomposition-δΔ2starδnstarδαstar.pdf", f)
end
@info "Done"
