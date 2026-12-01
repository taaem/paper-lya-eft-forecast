# %% Setup
@info "Running Sherwood simulation analysis..."
include("00-setup.jl")

# %% Generate linear PS with the Sherwood cosmo parameters
# The Sherwood sims were run with a different set of cosmo parameters
Aₛ = 2.2e-9
nₛ = 0.961
Ωm = 0.308
Ωb = 0.0482
ΩΛ = 0.692
h = 0.678

@info "Re-Calculating linear power spectrum for Sherwood baseline parameters..."
cl = CLASS.get_classy().Class()

cl.set(
    merge(
        CLASS.get_default_CLASS_settings(1.0e4, [0.0]), Dict(
            "Omega_m" => Ωm,
            "Omega_b" => Ωb,
            "Omega_Lambda" => ΩΛ,
            "h" => h,
            "A_s" => Aₛ,
            "n_s" => nₛ,
        )
    )
)
cl.compute()

Hs = CLASS.H_CLASS(zs; cl = cl)
growths = CLASS.growth_CLASS(zs; cl = cl)
lrm = LymanRedshiftMapping(zs, Hs, growths, h)
pslin = CLASS.ps_CLASS(kslin; cl = cl)

# %% Load the sim
@info "Loading simulation data..."
# q_max = 0.042
data = load_data(:SHERWOOD, zs; datadir, k_cuts = (q_min, q_max))
scale = LoopsInTheForest.PowerLawEvolution(1.1^2, 2 * 2.6, 3.0).(zs)
# data = LymanDataModel(data; flux𝐏 = data.flux𝐏 .* scale, σ = data.σ .* scale, Σ = PDMat(Diagonal((vecflattened(data.σ .* scale)) .^ 2)))

# %% Compute 1D PS
@info "Computing 1D power spectrum..."
ps1d = model_1D𝐏(model_lin𝐏(pslin), lrm)()

# %% Setup Turing model without contaminants
@info "Setting up Turing model..."
model = model_flux𝐏(data; model_1D𝐏 = model_1D𝐏(ps1d), model_metals = model_metals_off(), model_hcds = model_hcds_off())

# %% Calculate best-fit point
@info "Calculating best-fit point..."
mle = let
    params = (; α_β = -1.0, γ_β = -0.5, α_F = 0.02, γ_F = 4.0, α_ct = -20.0, γ_ct = 1.5)
    maximum_likelihood(model, LBFGS(); initial_params = InitFromParams(params), maxiters = 100_000)
end

# %% Calculate χ²
@info "Saving best-fit summary..."
save_mode_diagnostic("01-sherwood-best-fit.txt", model, mle, data; description = "Sherwood best fit summary")

# %% Plot the best-fit results
@info "Plotting best-fit results..."
let
    qsplot = VectorOfArrays([range(q_min, q_max, length = 100) for i in eachindex(zs)])
    m_bf = (model | mle.params)()
    ps1deft = flux𝐏(data, m_bf; qs = qsplot)

    f = Figure()
    ax = Makie.Axis(
        f[1, 1]; PLOT_EXCLUSION_PANEL...,
        xlabel = L"k \quad \left[\mathrm{s}\,\mathrm{km}^{-1}\right]",
        ylabel = L"A(z)\; k \; P_{\mathrm{1D}}(k) / \pi",
        limits = ((0.0, 0.03), (0.8e-2, 0.8)),
        yscale = log10, yticks = LogTicks(-2:0), yminorticks = IntervalsBetween(9),
    )
    foreach(enumerate(zs)) do (i_z, z)
        label = L"z = %$(string(z))"
        lines!(
            qsplot[i_z],
            scale[i_z] .* qsplot[i_z] .* ps1deft[i_z] / π;
            color = zcolor(length(zs))[i_z], label
        )
        # errorbars!(
        #     data.qs[i_z],
        #     scale[i_z] .* data.qs[i_z] .* data.flux𝐏[i_z] / π,
        #     scale[i_z] .* data.qs[i_z] .* data.σ[i_z] / π
        # )
        scatter!(
            data.qs[i_z],
            scale[i_z] .* data.qs[i_z] .* data.flux𝐏[i_z] / π;
            color = zcolor(length(zs))[i_z], label, strokewidth = 0.4
        )
    end
    text!(ax, 0.97, 0.03; space = :relative, text = "Sherwood", align = (:right, :bottom))
    axislegend(ax; position = :lt, merge = true, orientation = :horizontal, nbanks = 2)
    resize_to_layout!(f)
    save(joinpath(resultdir, "01-sherwood-ps1d.pdf"), f)
    f
end

# %%
