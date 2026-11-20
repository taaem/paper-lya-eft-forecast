# %% Setup
@info "Running DM model analysis from compressed parameters..."
include("00-setup.jl")

# %% Load mock data with appropriate data cuts
@info "Loading mock data..."
data_mock, fluxinput = load_data(:MOCK, zs, datadir = datadir; k_cuts = (q_min, q_max))

# %% Load compressed Fisher matrix
@info "Loading compressed Fisher matrix from $(joinpath(resultdir, "04-fisher-compressed.jld2"))..."
F = jldopen(joinpath(resultdir, "04-fisher-compressed.jld2"))["F"]
params_nt = merge((; δΔ2star = 0.0, δnstar = 0.0), generate_model_params(fluxinput))
θ = ComponentArray(params_nt)
scenarios = (; conservative = :conservative, moderate = :moderate, aggressive = :aggressive)
cov = NamedTuple(
    [
        scenario => ComponentMatrix(
            Symmetric(inv(F + prior_to_fisher!(zero(F), prior_from_scenario(scenario, θ)))),
            ComponentArrays.getaxes(F)
        )[(:δΔ2star, :δnstar), (:δΔ2star, :δnstar)]
            for scenario in keys(scenarios)
    ]
)

# %% Define functions
Δ2star_ref, nstar_ref, αstar_ref = extract_compressed_parameters(pslin, lrm)
dist_desi = MvNormal([Δ2star_ref, nstar_ref], get_DESI_compressed_covariance())
dists = NamedTuple([scenario => MvNormal([Δ2star_ref, nstar_ref], cov[scenario]) for scenario in keys(scenarios)])

αgrid = logrange(0.02, 10.0, 20)
δrange = (1.0, 0.01)
parametergrid = [(α, δ = δrange) for α in αgrid]
# The thresholds for exclusion
# 95% CL one sided -> 90% CL two sided (https://people.richland.edu/james/lecture/m170/tbl-chi.html)
threshold = χ²threshold(0.95; sides = 1)
scenarios = (; conservative = :conservative, moderate = :moderate, aggressive = :aggressive)

@info "Running parameter scan for β = $(β_wdm), γ = $(γ_wdm), scenarios = $(keys(scenarios))..."

results = map(scenarios) do scenario
    @info "Computing $(scenario)..."
    distribution = dists[scenario]

    model = model_lin𝐏_αβγδ_compressed(pslin, distribution.μ, distribution.Σ, lrm) | (; β = β_wdm, γ = γ_wdm)

    scan = LineScan(parametergrid, (lp, lp_ref) -> LoopsInTheForest.score_sqrtΔχ²(lp, lp_ref; offset = threshold), A42())

    scan(nothing, model; find_zero_args = (; xatol = 0.001), estimator = MLE())
end

transfer_square = CLASS.get_matter_transfer_square(collect(kslin), Aₛ, nₛ; cl = cl)
fiducial_compressed = extract_compressed_parameters(pslin, lrm)
fiducial_params = (; Aₛ, nₛ, αₛ, Δ2star = fiducial_compressed[1], nstar = fiducial_compressed[2], αstar = fiducial_compressed[3])
params_compressed = merge((; δΔ2star = 0.0, δnstar = 0.0, δαstar = 0.0), generate_model_params(fluxinput))

model_comp = fix(model_lin𝐏_compressed(transfer_square, lrm, fiducial_params), (; δαstar = 0.0))
# model_comp = model_lin𝐏_compressed(transfer_square, lrm, fiducial_params)
δΔ2starrange = range(-0.2, 0.5; length = 25)
δnstarange = range(-0.5, 0.5; length = 25)
# δαstarrange = range(-0.5, 0.5; length = 9)
pg_comp = [(; δΔ2star, δnstar) for δΔ2star in δΔ2starrange, δnstar in δnstarange]

gs_comp = GridScan(pg_comp)
gs_result = gs_comp(data_mock, model_comp; initial_params = params_compressed, model_1D𝐏_args = (lrm,), prior = prior_from_scenario(:moderate, params_compressed), maxiters = 10_000, estimator = MAP(), solver = NewtonTrustRegion(initial_delta = 0.01), adtype = DI.SecondOrder(AutoForwardDiff(), AutoForwardDiff()))

compitp = pchip_interp((δΔ2starrange, δnstarange), map(sp -> sp.mode.lp, gs_result); extrap = Extrap(:clamp))

@model function model_lin𝐏_αβγδ_compressed_scan(lin𝐏, compitp, lrm, fiducial_params)
    # Priors on parameters
    α ~ LogUniform(0.01, 10.0)
    β ~ Uniform(0.5, 5.0)
    γ ~ Uniform(-5.0, 0.0)
    δ ~ Uniform(0.0, 1.0)

    ks = logrange(minimum(lin𝐏.x), maximum(lin𝐏.x), 1000)
    lin𝐏_mod = LogLogInterpolation(ks, lin𝐏_αβγδ.(Ref(lin𝐏), ks, α, β, γ, δ); extrap = Extrap(:extend))

    # Extract the compressed parameters
    compressed_params = extract_compressed_parameters(lin𝐏_mod, lrm)
    Δ2star := compressed_params[1]
    nstar := compressed_params[2]
    αstar := compressed_params[3]

    δΔ2star := Δ2star - fiducial_params[1]
    δnstar := nstar - fiducial_params[2]
    δαstar := αstar - fiducial_params[3]

    # Likelihood
    @addlogprob! compitp(δΔ2star, δnstar)
end

results_scan = let scenario = :moderate
    @info "Computing scan for $(scenario)..."

    model = model_lin𝐏_αβγδ_compressed_scan(pslin, compitp, lrm, fiducial_compressed) | (; β = β_wdm, γ = γ_wdm)

    scan = LineScan(parametergrid, (lp, lp_ref) -> LoopsInTheForest.score_sqrtΔχ²(lp, lp_ref; offset = threshold), A42())

    scan(nothing, model; find_zero_args = (; xatol = 0.001), estimator = MLE())
end

# results_desi = let
#     @info "Computing DESI scenario..."

#     model = model_lin𝐏_αβγδ_compressed(pslin, dist_desi.μ, dist_desi.Σ, lrm) | (; β = β_wdm, γ = γ_wdm)

#     scan = LineScan(parametergrid, (lp, lp_ref) -> LoopsInTheForest.score_sqrtΔχ²(lp, lp_ref; offset = threshold), A42())

#     scan(nothing, model; find_zero_args = (; xatol = 0.001), estimator = MLE())
# end


# Load the EFT results
@info "Loading EFT results from $(joinpath(resultdir, "03-delta-profile.jld2"))..."
i_m = 2
eft_results = jldopen(joinpath(resultdir, "03-delta-profile.jld2"))["results_wdm"]

# %% Plot (same as before)
@info "Plotting results..."
let
    f = Figure(size = (0.7 * PLOT_DEFAULT_WIDTH, PLOT_DEFAULT_HEIGHT), figure_padding = (3, 3, 3, 3))
    ax = Makie.Axis(
        f[1, 1]; PLOT_EXCLUSION_PANEL...,
        xscale = log10,
        xlabel = L"k_\mathrm{step} \quad \left[h\;\mathrm{Mpc}^{-1}\right]",
        ylabel = L"1 - \delta",
        # yticks = 0.0:0.1:1.0,
        yticks = LogTicks(-2:1),
        yminorticks = IntervalsBetween(9),
        yscale = log10,
        xticks = LogTicks(-1:2),
        xminorticks = IntervalsBetween(9), xticksmirrored = false,
        limits = ((1.0e-1, 4.0e1), (2.999e-2, 1.0)),
    )

    # Add secondary axis for the corresponding α
    axtop = Makie.Axis(
        f[1, 1];
        xaxisposition = :top,
        xscale = log10,
        xlabel = L"\alpha \quad \left[\mathrm{Mpc}\;h^{-1}\right]",
        xticks = LogTicks(-2:1),
        xminorticksvisible = true, xminorticks = IntervalsBetween(9), xticksmirrored = false,
    )
    hidespines!(axtop)
    hideydecorations!(axtop)
    xlims!(axtop, 1.0e1, 1 / 40)

    plot_eft = let scenario = :moderate, r = eft_results[:moderate]
        colors = DEFAULT_COLORS[scenario]

        αs, δs, _ = extract(r)
        ks = reverse(1 ./ αs)
        ks_fg = logrange(extrema(ks)..., length = 1000)
        # Smooth interpolation of the limit, no overshooting
        δs_itp = pchip_interp(ks, reverse(δs))

        # Fill band
        p_band = band!(ax, ks_fg, ones(length(ks_fg)), 1 .- δs_itp(ks_fg); color = lighten(colors[:contourf], CONTOUR_LIGHTENING), alpha = 1.0)
        # Limit curves
        lines!(ax, ks_fg, 1 .- δs_itp(ks_fg); linewidth = 1.5, color = colors[:lines])
        # Construct Legend Element manually
        band_line = LineElement(; color = colors[:lines], points = Point2f[(0, 0), (1, 0)])

        [p_band, band_line]
    end

    plot_compressed = let r = results_scan
        color = DEFAULT_COLORS[:compressed][:lines]
        αs, δs, _ = extract(r)
        ks = reverse(1 ./ αs)
        ks_fg = logrange(extrema(ks)..., length = 1000)
        # Smooth interpolation of the limit, no overshooting
        δs_itp = pchip_interp(ks, reverse(δs))
        # Limit curves
        lines!(ax, ks_fg, 1 .- δs_itp(ks_fg); color = color)
    end

    plot_compressed_gaussian = let r = results[:moderate]
        color = DEFAULT_COLORS[:compressed][:lines]
        αs, δs, _ = extract(r)
        ks = reverse(1 ./ αs)
        ks_fg = logrange(extrema(ks)..., length = 1000)
        # Smooth interpolation of the limit, no overshooting
        δs_itp = pchip_interp(ks, reverse(δs))

        lines!(ax, ks_fg, 1 .- δs_itp(ks_fg); color = color, linestyle = :dash)
    end

    vlines!(ax, 0.009 * lrm.velocity_conversions[zs .≈ 3.0], color = (:black, 0.5), linewidth = 0.8, linestyle = :dot)
    text!(
        ax, 0.009 * first(lrm.velocity_conversions[zs .≈ 3.0]), 4.0e-2;
        text = L"k_\star|_{z=3}", color = (:black, 0.8), align = (:left, :center), offset = (2, 0)
    )

    text!(ax, 0.97, 0.03; space = :relative, text = "Moderate", align = (:right, :bottom))
    # Real legend for the curves
    axislegend(
        ax,
        [plot_eft, plot_compressed, plot_compressed_gaussian],
        ["EFT", "Compr. (Profile)", "Compr. (Gaussian)"];
        position = :lt, patchsize = (13, 13), framevisible = true, rowgap = 3
    )

    resize_to_layout!(f)

    save(joinpath(resultdir, "07-delta-profile-compressed-comparison.pdf"), f)
    f
end

# %%
