# %% Setup
@info "Running DM model analysis..."
include("00-setup.jl")

# %% Load mock data with appropriate data cuts
@info "Loading mock data..."
data_mock, fluxinput = load_data(:MOCK, zs, datadir = datadir; k_cuts = (q_min, q_max))
data_mock_forecast = scale_mock(data_mock)

# %%
@info "Setting up grid and thresholds for parameter scan..."
# The grid in α
αgrid = logrange(0.02, 10.0, 20)
δrange = (1.0, 0.01)
parametergrid = [(α, δ = δrange) for α in αgrid]
# The thresholds for exclusion
# 95% CL one sided -> 90% CL two sided (https://people.richland.edu/james/lecture/m170/tbl-chi.html)
threshold = χ²threshold(0.95; sides = 1)
@info "Using Δχ²-threshold: $(threshold)"

scan = LineScan(parametergrid, (mode, mode_ref) -> LoopsInTheForest.score_sqrtΔχ²(mode, mode_ref; offset = threshold), A42())

# %%
m_linear = model_lin𝐏_αβγδ(pslin)
results_wdm = map(scenarios) do scenario
    @info "Computing WDM-like shape for scenario = $(scenario)..."
    params = generate_model_params(fluxinput)
    prior = prior_from_scenario(scenario, params)
    scan(data_mock, m_linear | (; β = β_wdm, γ = γ_wdm); initial_params = params, model_1D𝐏_args = (lrm,), prior = prior, find_zero_args = (; xatol = 0.001), maxiters = 10_000, solver = NewtonTrustRegion(initial_delta = 0.01), adtype = DI.SecondOrder(AutoForwardDiff(), AutoForwardDiff()))
end

@info "Running parameter scan for βs = $(collect(βs)), γs = $(collect(γs)), scenario = :moderate..."
results_shapes = map(dm_models) do shapeparams
    @info "Computing $shapeparams..."
    scenario = :moderate
    params = generate_model_params(fluxinput)
    prior = prior_from_scenario(scenario, params)
    scan(data_mock, m_linear | shapeparams; initial_params = params, model_1D𝐏_args = (lrm,), prior = prior, find_zero_args = (; xatol = 0.001), maxiters = 10_000, solver = NewtonTrustRegion(initial_delta = 0.01), adtype = DI.SecondOrder(AutoForwardDiff(), AutoForwardDiff()))
end

results_forecast = map(scenarios) do scenario
    @info "Computing forecast for (β = $(β_wdm), γ = $(γ_wdm)), scenario = $(scenario)..."
    params = generate_model_params(fluxinput)
    prior = prior_from_scenario(scenario, params)
    scan(data_mock_forecast, m_linear | (; β = β_wdm, γ = γ_wdm); initial_params = params, model_1D𝐏_args = (lrm,), prior = prior, find_zero_args = (; xatol = 0.001), maxiters = 10_000, solver = NewtonTrustRegion(initial_delta = 0.01), adtype = DI.SecondOrder(AutoForwardDiff(), AutoForwardDiff()))
end

# %% Save results
# Only save a thin representation for easier reconstruction
@info "Saving results to $(joinpath(resultdir, "03-delta-profile.jld2"))..."
jldsave(
    joinpath(resultdir, "03-delta-profile.jld2");
    results_wdm = map(l1 -> map(LoopsInTheForest.slim, l1), results_wdm),
    results_shapes = map(l1 -> map(LoopsInTheForest.slim, l1), results_shapes),
    results_forecast = map(l1 -> map(LoopsInTheForest.slim, l1), results_forecast),
    parametergrid, threshold, βs, γs, β_wdm, γ_wdm, dm_models,
)
