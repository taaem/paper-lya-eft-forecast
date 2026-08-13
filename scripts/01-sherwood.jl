# %% Setup
include("00-setup.jl")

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
pslin = CLASS.ps_CLASS(kslin; cl = cl)
@info "Linear PS calculated"

# %% Load the sim
@info "Loading simulation..."
# q_max = 0.07
data = load_data(:SHERWOOD, zs; datadir, q_cut = (q_min, q_max))
scale = 1 .* ((1 .+ zs) ./ 4) .^ 2.6
data = merge(data, (; P = data.P .* scale', P_vec = vec(data.P .* scale'), σ = data.σ .* scale', Σ = Diagonal(vec(data.σ .* scale'))))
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
            γ_β = -0.5,
            α_F = 0.02,
            γ_F = 4.0,
            α_ct = 20.0,
            γ_ct = 1.5,
        ),
    )
    maximum_likelihood(
        model, LBFGS(); initial_params = InitFromParams(params), maxiters = 100_000
    )
end
@info "Best-fit point calculated"

# %% Calculate χ²
save_mode_diagnostic("01-sherwood-best-fit.txt", mle, ps1d, data; description = "Sherwood best fit summary", include_nuissance = false)
@info "Diagnostics saved"

# %% Plot the best-fit results
let
    qsplot = stack(collect(logrange(extrema(data.qs[:, i])..., 1000) for i in eachindex(zs)))
    params_bf = LyαTopEFT.BiasParameters(; NamedTuple(mle.params[@varname(bias)])...)
    ps1deft = LyαTopEFT.ps1d_eft(Float64, qsplot, zs, ps1d; bias_params = params_bf)

    f = Figure(size = (440, 250); fontsize = 11, palette = (color = cgrad(:batlow, length(zs); categorical = true),))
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
    entries = map(Iterators.reverse(enumerate(zs))) do (i_z, z)
        _line = lines!(
            qsplot[:, i_z],
            scale[i_z] .* qsplot[:, i_z] .* ps1deft[:, i_z];
            label = L"z = %$(string(z))",
            color = Cycled(i_z),
        )
        errorbars!(
            data.qs[:, i_z],
            scale[i_z] .* data.qs[:, i_z] .* data.P[:, i_z],
            scale[i_z] .* data.qs[:, i_z] .* data.σ[:, i_z];
            whiskerwidth = 5,
            linewidth = 0.5,
            color = :black
        )
        _scatter = scatter!(
            data.qs[:, i_z],
            scale[i_z] .* data.qs[:, i_z] .* data.P[:, i_z],
            color = Cycled(i_z),
            strokecolor = :black,
            strokewidth = 0.5,
            markersize = 5
        )
        [_line, _scatter]
    end
    axislegend(
        ax,
        entries,
        [L"z = %$(string(z))" for z in reverse(zs)], ;
        rowgap = 0, nbanks = 2, position = :rb, labelsize = 9, orientation = :horizontal
    )
    save(joinpath(resultdir, "01-sherwood-ps1d.pdf"), f; backend = CairoMakie, pt_per_unit = 1.0)
end
@info "Plot saved"
