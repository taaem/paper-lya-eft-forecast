# %%
include("00-setup.jl")

# %%
data_mock_ref, fluxinput_ref = load_data(:MOCK, zs, datadir = datadir; k_cuts = (q_min, q_max))
data_desi = load_data(:DESI, zs, datadir = datadir, k_cuts = (q_min, q_max))
data_desi_forecast = scale_mock(data_desi)

# %%
models = [(; α = 1 / 2, β = β_wdm, γ = γ_wdm, δ = 0.7), (; α = 1 / 2, β = β_wdm, γ = γ_wdm, δ = 0.8)]
ps1d_raw = [(model_1D𝐏(model_lin𝐏_αβγδ(pslin), lrm) | m)() for m in models]

fluxinput = map(models, ps1d_raw) do model, ps1d
    mle = maximum_likelihood(
        fix(model_flux𝐏(data_mock_ref; model_1D𝐏 = model_1D𝐏(ps1d)), generate_model_params(fluxinput_ref)[filter(k -> !(k in (:α_F,)), keys(generate_model_params(fluxinput_ref)))]),
        LBFGS();
        initial_params = InitFromParams(generate_model_params(fluxinput_ref)),
        maxiters = 10_000
    )
    @info "Shifted" α_F = mle.params[@varname(α_F)]
    LymanFluxInput(
        ps1d,
        LymanBiasParameters(;
            α_β = fluxinput_ref.bias.β.α, γ_β = fluxinput_ref.bias.β.γ,
            α_F = mle.params[@varname(α_F)], γ_F = fluxinput_ref.bias.F.γ,
            α_ct = fluxinput_ref.bias.ct.α, γ_ct = fluxinput_ref.bias.ct.γ,
        ),
        fluxinput_ref.metals, fluxinput_ref.hcds
    )
end
# Build data tuple using the DESI covariance
data_mock = [LymanDataModel(data_desi; flux𝐏 = flux𝐏(data_desi, f)) for f in fluxinput]
data_mock_forecast = scale_mock.(data_mock)

# %%
map(data_mock, models) do data, m
    f = Figure()
    ax1 = Makie.Axis(
        f[1, 1];
        yscale = log10,
        xlabel = L"k \quad \left[\mathrm{s}\,\mathrm{km}^{-1}\right]",
        ylabel = L"k \; P_{\mathrm{1D}}(k) / \pi",
        limits = ((0.0, 0.03), (0.8e-2, 0.4)),
        yticks = LogTicks(-2:0),
        yminorticks = IntervalsBetween(9),
    )

    map(enumerate(zs)) do (i_z, z)
        errorbars!(
            ax1,
            data.qs[i_z],
            data.qs[i_z] .* data.flux𝐏[i_z] / π,
            data.qs[i_z] .* data.σ[i_z] / π,
            color = :black
        )
        scatter!(
            ax1,
            data.qs[i_z],
            data.qs[i_z] .* data.flux𝐏[i_z] / π,
            color = zcolor(length(zs))[i_z],
            strokecolor = :black,
        )
    end

    axislegend(
        ax1,
        [MarkerElement(marker = :circle, color = zcolor(length(zs))[i_z], strokecolor = :black) for (i_z, z) in enumerate(zs)],
        [L"z = %$(string(z))" for z in zs];
        nbanks = 2, position = :lt, orientation = :horizontal
    )

    save("$resultdir/08-mock-ps1d-$(m.δ).pdf", f; backend = CairoMakie, pt_per_unit = 1.0)
    f
end

# %%
αs = 1 ./ logrange(1.0e-1, 1.0e1; length = 50)
δs = range(0.6, 1.0; length = 50)
βs = range(0, 10, length = 40)
γs = range(-10, 0, length = 40)
pg_αδ = [(; α, δ) for α in αs, δ in δs]
pg_βγ = [(; β, γ) for β in βs, γ in γs]

gs_αδ = GridScan(pg_αδ)
gs_βγ = GridScan(pg_βγ)

# %%
m = model_lin𝐏_αβγδ(pslin)

# %%
@info "Running parameter scan for" αs δs βs γs
params = generate_model_params.(fluxinput)
scenarios = (; conservative = (:conservative, MAP()), moderate = (:moderate, MAP()), aggressive = (:aggressive, MAP()))

results_αδ = map(scenarios) do (scenario, estimator)
    @info "Computing α-δ scan" scenario estimator
    prior = prior_from_scenario.(scenario, params)
    map(enumerate(models)) do (i, (_, β, γ, _))
        @info β γ
        map([data_mock, data_mock_forecast]) do data
            gs_αδ(data[i], m; extra_vars = (; β, γ), model_1D𝐏_args = (lrm,), prior = prior[i], initial_params = params[i], maxiters = 10_000, estimator = estimator, solver = NewtonTrustRegion(initial_delta = 0.01), adtype = DI.SecondOrder(AutoForwardDiff(), AutoForwardDiff()))
        end
    end
end

results_βγ = map(scenarios) do (scenario, estimator)
    @info "Computing β-γ scan" scenario estimator
    prior = prior_from_scenario.(scenario, params)
    map(enumerate(models)) do (i, (α, _, _, δ))
        @info α δ
        map([data_mock, data_mock_forecast]) do data
            gs_βγ(data[i], m; extra_vars = (; α, δ), model_1D𝐏_args = (lrm,), prior = prior[i], initial_params = params[i], maxiters = 10_000, estimator = estimator, solver = NewtonTrustRegion(initial_delta = 0.01), adtype = DI.SecondOrder(AutoForwardDiff(), AutoForwardDiff()))
        end
    end
end

# @info "Running the DESI scan..."
# desi_models = [
#     merge(generate_model_params(MetalContaminants()), generate_model_params(HCDContaminants())),
#     generate_model_params(HCDContaminants()),
#     (;),
# ]

# desi_prior = merge(default_prior(), (; γ_ct = Uniform(-10, 10)))
# results_desi_αδ = map(desi_models) do model
#     m_desi = fix(model_flux𝐏(data_desi; model_1D𝐏 = model_1D𝐏(model_1D𝐏(model_lin𝐏(pslin), lrm)()), model_bias = LoopsInTheForest.model_bias(desi_prior), model_metals = model_metals = LoopsInTheForest.model_metals(desi_prior), model_hcds = LoopsInTheForest.model_hcds(desi_prior)), model)
#     mle_desi = maximum_likelihood(m_desi, LBFGS(); initial_params = InitFromParams(merge(generate_model_params(fluxinput_ref), (; α_ct = 9, γ_ct = 5))), maxiters = 50_000)
#     @info "MLE for DESI scan with model = $(model)" mle_desi
#     map([data_desi, data_desi_forecast]) do data
#         gs_αδ(data, m; extra_vars = (; β = β_wdm, γ = γ_wdm), model_1D𝐏_args = (lrm,), prior = desi_prior, fixed_params = model, initial_params = merge(NamedTuple(mle_desi.params), (; α_ct = 9, γ_ct = 5)), maxiters = 10_000, estimator = MLE(), solver = LBFGS())
#     end
# end

# %%
@info "Saving results to $(joinpath(resultdir, "08-dm-mock-scan.jld2"))..."
@save joinpath(resultdir, "08-dm-mock-scan.jld2") results_αδ = map(l1 -> map(l2 -> map(l3 -> LoopsInTheForest.slim.(l3), l2), l1), results_αδ) results_βγ = map(l1 -> map(l2 -> map(l3 -> LoopsInTheForest.slim.(l3), l2), l1), results_βγ) pg_αδ pg_βγ models scenarios αs δs βs γs β_wdm γ_wdm

# Profile at the full truth (α, β, γ, δ) — same settings as the GridScans
lp_truth = map(scenarios) do (scenario, estimator)
    prior = prior_from_scenario.(scenario, params)
    map(eachindex(models)) do i
        map([data_mock, data_mock_forecast]) do data
            LoopsInTheForest.profile(
                data[i], m, models[i];
                𝐏s1D = ps1d_raw[i], model_1D𝐏_args = (lrm,),
                prior = prior[i], initial_params = params[i], maxiters = 10_000, estimator,
                solver = NewtonTrustRegion(initial_delta = 0.01),
                adtype = DI.SecondOrder(AutoForwardDiff(), AutoForwardDiff())
            ).lp
        end
    end
end
@save joinpath(resultdir, "08-truth-lp.jld2") lp_truth
