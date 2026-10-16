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
@info "Running parameter scan for βs = $(βs), γs = $(γs), scenarios = $(keys(scenarios))..."
m_linear = model_lin𝐏_αβγδ(pslin)
results = map(βs, γs) do β, γ
    @info "Computing β = $(β), γ = $(γ)..."
    map(scenarios) do scenario
        @info "Computing $(scenario)..."
        params = generate_model_params(fluxinput)
        prior = prior_from_scenario(scenario, params)
        scan(data_mock, m_linear | (; β, γ); initial_params = params, model_1D𝐏_args = (D₊s, velocity_conversion), prior = prior, find_zero_args = (; xatol = 0.01), maxiters = 50_000)
    end
end

results_forecast = let β = βs[2], γ = γs[2], scenario = :moderate
    @info "Computing forecast for β = $(β), γ = $(γ), scenario = $(scenario)..."
    params = generate_model_params(fluxinput)
    prior = prior_from_scenario(scenario, params)
    scan(data_mock_forecast, m_linear | (; β, γ); initial_params = params, model_1D𝐏_args = (D₊s, velocity_conversion), prior = prior, find_zero_args = (; xatol = 0.01), maxiters = 50_000)
end

# %% Save results
# Only save a thin representation for easier reconstruction
@info "Saving results to $(joinpath(resultdir, "03-delta-profile.jld2"))..."
jldsave(
    joinpath(resultdir, "03-delta-profile.jld2");
    results = map(l1 -> map(l2 -> map(LoopsInTheForest.slim, l2), l1), results),
    results_forecast = LoopsInTheForest.slim.(results_forecast), parametergrid, threshold
)
