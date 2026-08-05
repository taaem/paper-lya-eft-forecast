# %% Setup
include("00-setup.jl")
# Redshift range
zs = [3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.2]

# %% Generate linear PS with the Sherwood cosmo parameters
# The Sherwood sims were run with a different set of cosmo parameters
Aₛ = 2.2e-9
nₛ = 0.961
Ωm = 0.308
Ωb = 0.0482
ΩΛ = 0.692
h = 0.678

@info "Calculating linear PS..."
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

velocity_conversion = CLASS.get_velocity_conversion(zs; cl = cl)
D₊s = CLASS.growth_CLASS(zs; cl = cl)
pslin = CLASS.load_or_generate_ps(resultdir; cl = cl, filename = "pslin_sherwood.h5")
@info "Linear PS calculated"

# %% Load the sim
@info "Loading simulation..."
data = load_data(:SHERWOOD, zs; datadir, q_cut = (1.0e-3, 3.0e-2))
@info "Simulation loaded"

# %% Compute 1D PS
@info "Computing 1D PS..."
ps1d = LyαTopEFT.solve_oneloop_and_project(pslin, D₊s, velocity_conversion, zs)
@info "1D PS computed"

# %% Setup Turing model without contaminants
@info "Setting up Turing model..."
model = LyαTopEFT.model_1d(
    ps1d, data; fit_LyaSiIII = false, fit_LyaSiII = false, fit_SiII_SiII = false, fit_hcd = false
)
@info "Turing model set up"

# %% Calculate best-fit point
@info "Calculating best-fit point..."
mle = let
    params = VarNamedTuple(;
        bias = VarNamedTuple(;
            α_β = -1.0,
            γ_β = -3.0,
            α_F = 0.005,
            γ_F = -6.0,
            α_ct = -10.0,
            γ_ct = 3.5,
        )
    )
    maximum_likelihood(
        model, LBFGS(); initial_params = InitFromParams(params)
    )
end
@info "Best-fit point calculated"

# %% Calculate χ²
ps1d_bf = LyαTopEFT.ps1d_eft(Float64, data.qs, zs, ps1d; bias_params = LyαTopEFT.BiasParameters((NamedTuple(mle.params[@varname(bias)])...)))
χ² = sum((ps1d_bf .- data.P) .^ 2 ./ data.σ .^ 2)
dof = length(data.P) - length(mle.params)

reduced_χ² = χ² / dof
p_value = ccdf(Chisq(dof), χ²)

# %% Save some diagnostics
open(joinpath(resultdir, "01-sherwood-best-fit.txt"), "w") do io
    println(io, "ΛCDM best fit summary for SHERWOOD")
    println(io, "="^60)
    println(io, "log-likelihood : $(mle.lp)")
    println(io, "χ² : $χ²")
    println(io, "reduced χ² : $reduced_χ²")
    println(io, "p-value : $p_value")
    println(io)

    println(io, "--- Best-fit parameters ---")
    show(io, DataFrame(coeftable(mle)))
end
@info "Diagnostics saved"

# %% Plot the best-fit results
let
    qsplot = stack(collect(logrange(extrema(data.qs[:, i])..., 1000) for i in eachindex(zs)))
    params_bf = LyαTopEFT.BiasParameters{Float64}(NamedTuple(mle.params[@varname(bias)])...)
    ps1deft = LyαTopEFT.ps1d_eft(Float64, qsplot, zs, ps1d; bias_params = params_bf)
    scale = 0.4 .^ (3.0 .- zs)

    f = Figure(size = (440, 250); fontsize = 11)
    ax = Makie.Axis(
        f[1, 1];
        yscale = log10,
        xlabel = L"k \quad \left[\mathrm{s}\,\mathrm{km}^{-1}\right]",
        ylabel = L"A(z)\; k \; P_{\mathrm{1D}}(k)",
        limits = ((0.0, 0.03), (3.0e-2, 1.0)),
        yticks = [1.0e-2, 1.0e-1, 1.0e0],
        yminorticksvisible = true, yminorgridvisible = true,
        yminorticks = vcat((2:9) .* 1.0e-2, (2:9) .* 1.0e-1)
    )
    for (i_z, z) in Iterators.reverse(enumerate(zs))
        errorbars!(
            data.qs[:, i_z],
            scale[i_z] .* data.qs[:, i_z] .* data.P[:, i_z],
            scale[i_z] .* data.qs[:, i_z] .* data.σ[:, i_z];
            whiskerwidth = 5,
            linewidth = 0.5,
            color = :black
        )
        scatter!(
            data.qs[:, i_z],
            scale[i_z] .* data.qs[:, i_z] .* data.P[:, i_z],
            color = Cycled(i_z),
            strokecolor = :black,
            strokewidth = 0.5,
            markersize = 5
        )
        lines!(
            qsplot[:, i_z],
            scale[i_z] .* qsplot[:, i_z] .* ps1deft[:, i_z];
            label = L"z = %$(string(z))",
            color = Cycled(i_z),
        )
    end
    f[1, 2] = Legend(f, ax)
    save(joinpath(resultdir, "01-sherwood-ps1d.pdf"), f; backend = CairoMakie, pt_per_unit = 1.0)
    f
end
@info "Plot saved"
