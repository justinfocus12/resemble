# =============================================================================
# shallow_water_turbulence.jl
#
# Turbulent statistical steady state in the shallow water equations
# on a rotating sphere, using SpeedyWeather.jl.
#
# PHYSICS OVERVIEW
# ────────────────
# The rotating shallow water equations (SWE) on the sphere are:
#
#   ∂ζ/∂t + ∇·((ζ+f)𝐮) = F_ζ  – r·ζ  + ν∇²ⁿζ
#   ∂δ/∂t + ∇·∇(K+Φ) – ∇×((ζ+f)𝐮) = – r·δ  + ν∇²ⁿδ
#   ∂η/∂t + ∇·(H𝐮)  = 0
#
# where ζ = relative vorticity, δ = divergence, f = Coriolis,
# η = free-surface displacement, K = kinetic energy, Φ = g·η,
# H = mean layer depth.
#
# To reach a nontrivial turbulent statistical steady state we need:
#
#   (1) FORCING  – injects energy at intermediate scales, preventing
#       the inverse cascade from leaving the system empty.
#       We use *stochastic stirring* of vorticity following Barnes &
#       Hartmann (2011): a spectrally-localised, spatially-correlated
#       Ornstein-Uhlenbeck noise added to the vorticity tendency at
#       each time step.
#
#   (2) LARGE-SCALE DRAG – removes energy at the largest scales,
#       preventing an unbounded inverse energy cascade.
#       We use a *linear (Rayleigh) drag* on vorticity & divergence
#       ("jet drag"), which mimics bottom friction or Ekman pumping.
#
#   (3) SMALL-SCALE DISSIPATION – removes enstrophy at small scales.
#       SpeedyWeather provides hyper-diffusion (∇⁸ by default on
#       vorticity & divergence) that is active automatically.  We can
#       tune its strength via the `HyperDiffusion` component.
#
# The energy injected by (1) cascades *inversely* to large scales
# where it is removed by (2), while enstrophy cascades forward to
# small scales where it is removed by (3).  This triple balance
# produces a nontrivial, turbulent, time-stationary state.
#
# SCRIPT STRUCTURE
# ────────────────
# Part A  – Quick start using SpeedyWeather's built-in components
#            (StochasticStirring + JetDrag).  Best for getting
#            started immediately.
#
# Part B  – Custom forcing & drag defined from scratch via the
#            AbstractForcing / AbstractDrag interface.  Demonstrates
#            how to write your own physics in SpeedyWeather.
#            Uses a *banded spectral* stochastic forcing that targets
#            a user-specified ring of wavenumbers, plus a *scale-
#            selective* large-scale drag that only acts on modes
#            below a wavenumber cutoff (mimicking a baroclinic energy
#            sink at large scales).
#
# Part C  – Online diagnostics via the Callback interface:
#            kinetic energy, enstrophy, and vorticity spectra are
#            recorded every N days while the model runs.
#
# REQUIREMENTS
# ────────────
#   julia> using Pkg
#   julia> Pkg.add("SpeedyWeather")   # v0.12 or later
#
# =============================================================================

using SpeedyWeather
using Dates
using Random

# ─────────────────────────────────────────────────────────────────────────────
# PART A  ─  Built-in components: StochasticStirring + JetDrag
# ─────────────────────────────────────────────────────────────────────────────
#
# SpeedyWeather ships StochasticStirring (vorticity forcing) and JetDrag
# (linear drag) as ready-to-use components.  This is the simplest path to
# a turbulent steady state and a good sanity-check before adding custom code.

function run_builtin(;
    trunc       = 63,       # spectral truncation  (T63 ≈ 200 km)
    nlayers     = 1,        # single-layer SWE
    H₀          = 10_000.0,  # mean layer depth [m] – sets the gravity wave speed
    lat_forcing = 45.0,     # latitude of stochastic stirring centre [°N/S]
    strength    = 5e-11,    # forcing amplitude [s⁻²]  (tuned for T63)
    drag_days   = 10.0,     # linear drag time scale [days]
    diff_power  = 4,        # hyper-diffusion exponent n  (∇²ⁿ)
    run_days    = 200,      # total integration time
    output      = true,
)
    println("\n=== PART A: Built-in forcing/drag ===")

    # 1. Spectral grid
    spectral_grid = SpectralGrid(trunc=trunc, nlayers=nlayers)

    # 2. Mean layer depth (sets Rossby radius λ_R = √(gH)/f)
    #    ShallowWaterModel uses the `layer_thickness` field of EarthAtmosphere
    #    (or you can pass it directly via the `orography` background height).
    #    The simplest way is a flat bottom + no orography.
    orography = NoOrography(spectral_grid)

    # 3. Stochastic stirring  (Barnes & Hartmann 2011; Vallis et al. 2004)
    #    Adds a spectrally-correlated random vorticity tendency.
    #    `latitude`  – Gaussian-weighted centre in degrees
    #    `strength`  – dimensional amplitude; tune to set energy injection rate
    #    `decorrelation_time` – e-folding time of the AR(1) process
    forcing = StochasticStirring(
        spectral_grid;
        latitude            = lat_forcing,
        strength            = Float32(strength),
        decorrelation_time  = Day(2),
    )

    # 4. Linear (Rayleigh / Ekman) drag on vorticity & divergence
    #    Acts on all scales – provides the large-scale energy sink.
    drag = JetDrag(spectral_grid; time_scale=Day(drag_days))

    # 5. Hyper-diffusion  (small-scale dissipation, always present)
    #    Default is ∇⁸; reduce `power` for stronger/weaker small-scale diss.
    diffusion = HyperDiffusion(spectral_grid; power=diff_power)

    # 6. Initial conditions: rest (random vorticity noise also works)
    initial_conditions = StartFromRest()

    # 7. Assemble the model
    model = ShallowWaterModel(;
        spectral_grid,
        orography,
        forcing,
        drag,
        diffusion,
        initial_conditions,
    )

    # 8. Initialize and run
    simulation = initialize!(model)
    run!(simulation; period=Day(run_days), output)

    println("Part A complete.  NetCDF output written if output=true.")
    return simulation
end


# ─────────────────────────────────────────────────────────────────────────────
# PART B  ─  Custom forcing and drag from the AbstractForcing / AbstractDrag
#             extension interface
# ─────────────────────────────────────────────────────────────────────────────
#
# SpeedyWeather's multiple-dispatch design lets you plug in new physics by:
#   1. Subtyping AbstractForcing (or AbstractDrag).
#   2. Implementing initialize!(forcing, progn, diagn, model).
#   3. Implementing forcing!(diagn, progn, model).
#      Inside forcing! you write to diagn.tendencies.vor_tend (vorticity
#      tendency in spectral space) etc.
#
# Here we implement:
#   BandedStochasticForcing – stochastic vorticity stirring confined to
#       a ring of total wavenumbers [ℓ_lo, ℓ_hi].  An AR(1) process
#       independently drives each coefficient in that band.
#
#   LargeScaleDrag – linear drag that only acts on wavenumbers ℓ ≤ ℓ_drag,
#       suppressing the inverse-cascade pileup at the domain scale without
#       damping the entire spectrum.

# ── B.1  BandedStochasticForcing ─────────────────────────────────────────────

"""
    BandedStochasticForcing{NF} <: AbstractForcing

Stochastic vorticity forcing localised to total wavenumbers in [ℓ_lo, ℓ_hi].
Each spectral coefficient in the band is driven by an independent AR(1)
(Ornstein-Uhlenbeck) process:

    ξ(t+Δt) = α·ξ(t) + σ·√(1-α²)·N(0,1)

where α = exp(-Δt/τ) is the autoregressive factor and σ sets the amplitude.

The vorticity tendency is incremented by ξ at every time step.
"""
Base.@kwdef mutable struct BandedStochasticForcing{NF} <: AbstractForcing
    # Parameters (set by user)
    ℓ_lo    :: Int     = 8       # lower wavenumber bound of forcing band
    ℓ_hi    :: Int     = 15      # upper wavenumber bound of forcing band
    σ       :: NF      = 1e-11   # noise amplitude [s⁻²]
    τ_days  :: Float64 = 2.0     # decorrelation time [days]

    # Internal state (filled by initialize!)
    noise_real :: Vector{NF}   = NF[]   # real parts of spectral noise coefficients
    noise_imag :: Vector{NF}   = NF[]   # imag parts
    band_index :: Vector{Int}  = Int[]  # flat spectral indices in the forcing band
    α          :: NF           = zero(NF)  # autoregressive factor
    rng        :: Xoshiro      = Xoshiro(12345)
end

# Constructor that infers NF from spectral_grid
function BandedStochasticForcing(spectral_grid::SpectralGrid; kwargs...)
    NF = spectral_grid.NF
    return BandedStochasticForcing{NF}(; kwargs...)
end

# initialize! is called once before the time loop
function SpeedyWeather.initialize!(
    F      :: BandedStochasticForcing,
    progn  :: PrognosticVariables,
    diagn  :: DiagnosticVariables,
    model  :: ModelSetup,
)
    # Time step in seconds
    Δt = model.time_stepping.Δt_sec

    # Autoregressive factor
    F.α = exp(-Δt / (F.τ_days * 86400))

    # Identify spectral indices in the forcing band
    # SpeedyWeather stores coefficients in a LowerTriangularMatrix (l, m).
    # Total wavenumber ℓ runs from 0 to trunc; for each ℓ, m goes 0..ℓ.
    trunc = model.spectral_grid.trunc
    idx   = Int[]
    for ℓ in F.ℓ_lo:min(F.ℓ_hi, trunc)
        for m in 0:ℓ
            # flat index in the lower-triangular layout: (trunc+2)*(trunc+1)/2 total
            # SpeedyWeather: row=ℓ+1, col=m+1, stored column-major
            push!(idx, (trunc + 2) * m + ℓ + 1)  # 1-based flat index
        end
    end
    F.band_index = idx
    n = length(idx)

    NF = model.spectral_grid.NF
    F.noise_real = zeros(NF, n)
    F.noise_imag = zeros(NF, n)

    println("  BandedStochasticForcing: $(n) spectral modes in ℓ ∈ [$(F.ℓ_lo), $(F.ℓ_hi)]")
    return nothing
end

# forcing! is called every time step; writes to diagn.tendencies
function SpeedyWeather.forcing!(
    diagn  :: DiagnosticVariables,
    progn  :: PrognosticVariables,
    lf     :: Int,
    model  :: ShallowWater,  # dispatch on shallow water model type
)
    F = model.forcing
    F isa BandedStochasticForcing || return nothing  # safety guard

    α, σ = F.α, F.σ
    σ_white = σ * sqrt(1 - α^2)

    # AR(1) update for each forced coefficient
    for k in eachindex(F.band_index)
        F.noise_real[k] = α * F.noise_real[k] + σ_white * randn(F.rng)
        F.noise_imag[k] = α * F.noise_imag[k] + σ_white * randn(F.rng)
    end

    # Accumulate into the vorticity tendency (layer 1, leapfrog index lf)
    vor_tend = diagn.layers[1].tendencies.vor_tend

    for (k, idx) in enumerate(F.band_index)
        vor_tend[idx] += Complex{eltype(F.noise_real)}(F.noise_real[k], F.noise_imag[k])
    end
    return nothing
end


# ── B.2  LargeScaleDrag ──────────────────────────────────────────────────────

"""
    LargeScaleDrag{NF} <: AbstractDrag

Linear (Rayleigh) drag applied *only* to wavenumbers ℓ ≤ ℓ_drag.  This
selectively damps the large-scale modes where the inverse energy cascade piles
up energy, without affecting the turbulent inertial range.

The drag tendency is:  ∂ζ/∂t|_drag = –ζ / τ_drag   for ℓ ≤ ℓ_drag.
"""
Base.@kwdef struct LargeScaleDrag{NF} <: AbstractDrag
    ℓ_drag      :: Int     = 4        # wavenumber cutoff for drag
    τ_days      :: Float64 = 20.0     # drag time scale [days]
    # internal: spectral indices to damp (set in initialize!)
    drag_index  :: Vector{Int}  = Int[]
    drag_factor :: Vector{NF}   = NF[]  # = Δt / τ_drag per mode
end

function LargeScaleDrag(spectral_grid::SpectralGrid; kwargs...)
    NF = spectral_grid.NF
    return LargeScaleDrag{NF}(; kwargs...)
end

function SpeedyWeather.initialize!(
    D      :: LargeScaleDrag,
    progn  :: PrognosticVariables,
    diagn  :: DiagnosticVariables,
    model  :: ModelSetup,
)
    trunc = model.spectral_grid.trunc
    Δt    = model.time_stepping.Δt_sec
    τ_sec = D.τ_days * 86400.0

    idx   = Int[]
    fac   = eltype(D.drag_factor)[]

    for ℓ in 0:min(D.ℓ_drag, trunc)
        for m in 0:ℓ
            push!(idx, (trunc + 2) * m + ℓ + 1)
            push!(fac, eltype(D.drag_factor)(Δt / τ_sec))
        end
    end
    append!(D.drag_index, idx)
    append!(D.drag_factor, fac)

    println("  LargeScaleDrag: $(length(idx)) modes with ℓ ≤ $(D.ℓ_drag), τ = $(D.τ_days) days")
    return nothing
end

function SpeedyWeather.drag!(
    diagn  :: DiagnosticVariables,
    progn  :: PrognosticVariables,
    lf     :: Int,
    model  :: ShallowWater,
)
    D = model.drag
    D isa LargeScaleDrag || return nothing

    vor_tend = diagn.layers[1].tendencies.vor_tend
    div_tend = diagn.layers[1].tendencies.div_tend

    # Current vorticity and divergence (leapfrog time step lf)
    vor = progn.layers[1].timesteps[lf].vor
    div = progn.layers[1].timesteps[lf].div

    for (k, idx) in enumerate(D.drag_index)
        f = D.drag_factor[k]
        vor_tend[idx] -= f * vor[idx]
        div_tend[idx] -= f * div[idx]
    end
    return nothing
end


# ── B.3  Custom diagnostics callback ─────────────────────────────────────────

"""
    TurbulenceStats <: AbstractCallback

Records total kinetic energy (KE) and enstrophy (Z) every `record_every` days.
Prints a running summary to stdout.
"""
mutable struct TurbulenceStats <: AbstractCallback
    record_every :: Day
    KE           :: Vector{Float64}
    Z            :: Vector{Float64}
    times        :: Vector{DateTime}
    schedule     :: Schedule
end

function TurbulenceStats(; record_every=Day(5))
    return TurbulenceStats(record_every, Float64[], Float64[], DateTime[], Schedule(record_every))
end

function SpeedyWeather.initialize!(
    cb     :: TurbulenceStats,
    progn  :: PrognosticVariables,
    diagn  :: DiagnosticVariables,
    model  :: ModelSetup,
)
    SpeedyWeather.initialize!(cb.schedule, progn.clock)
    empty!(cb.KE); empty!(cb.Z); empty!(cb.times)
    return nothing
end

function SpeedyWeather.callback!(
    cb     :: TurbulenceStats,
    progn  :: PrognosticVariables,
    diagn  :: DiagnosticVariables,
    model  :: ModelSetup,
)
    SpeedyWeather.isscheduled(cb.schedule, progn.clock) || return nothing

    # Grab grid-point velocities from the diagnostic layer
    layer = diagn.layers[1].grid_variables
    u = layer.u_grid
    v = layer.v_grid

    KE = 0.5 * mean(u.^2 .+ v.^2)

    # Enstrophy from grid-point vorticity
    # (NB: vorticity is scaled by radius inside run!; we use the grid field)
    ζ = layer.vor_grid
    Z  = 0.5 * mean(ζ.^2)

    push!(cb.KE, KE)
    push!(cb.Z, Z)
    push!(cb.times, progn.clock.time)

    t_days = round((progn.clock.time - cb.times[1]).value / 86_400_000, digits=1)
    @printf("  t=%6.1f d  |  KE = %.3e m²/s²  |  Ens = %.3e s⁻²\n", t_days, KE, Z)
    return nothing
end

SpeedyWeather.finalize!(cb::TurbulenceStats, args...) = nothing

using Printf
using Statistics: mean


# ── B.4  Assemble and run the custom model ───────────────────────────────────

function run_custom(;
    trunc       = 63,
    nlayers     = 1,
    ℓ_lo        = 8,      # forcing wavenumber band: lower bound
    ℓ_hi        = 15,     # forcing wavenumber band: upper bound
    σ_forcing   = 1.0e-11, # forcing amplitude [s⁻²]
    τ_forcing   = 2.0,    # forcing decorrelation time [days]
    ℓ_drag      = 4,      # drag wavenumber cutoff
    τ_drag      = 20.0,   # large-scale drag time scale [days]
    diff_power  = 4,      # hyper-diffusion power
    run_days    = 300,
    output      = true,
)
    println("\n=== PART B: Custom forcing/drag ===")

    spectral_grid = SpectralGrid(trunc=trunc, nlayers=nlayers)

    forcing = BandedStochasticForcing(
        spectral_grid;
        ℓ_lo   = ℓ_lo,
        ℓ_hi   = ℓ_hi,
        σ      = Float32(σ_forcing),
        τ_days = τ_forcing,
    )

    drag = LargeScaleDrag(
        spectral_grid;
        ℓ_drag = ℓ_drag,
        τ_days = τ_drag,
    )

    diffusion = HyperDiffusion(spectral_grid; power=diff_power)

    model = ShallowWaterModel(;
        spectral_grid,
        orography          = NoOrography(spectral_grid),
        forcing,
        drag,
        diffusion,
        initial_conditions = StartFromRest(),
    )

    # Add our custom callback to record turbulence statistics
    stats = TurbulenceStats(; record_every=Day(5))
    add!(model.callbacks, :turbulence_stats => stats)

    simulation = initialize!(model)
    run!(simulation; period=Day(run_days), output)

    println("\nPart B complete.")
    println("  KE time series: $(length(stats.KE)) snapshots")
    if !isempty(stats.KE)
        println("  Mean KE (last half) = $(round(mean(stats.KE[end÷2:end]), sigdigits=3)) m²/s²")
        println("  Mean Ens (last half) = $(round(mean(stats.Z[end÷2:end]), sigdigits=3)) s⁻²")
    end

    return simulation, stats
end


# ─────────────────────────────────────────────────────────────────────────────
# MAIN  ─  Choose which part to run
# ─────────────────────────────────────────────────────────────────────────────
#
# Comment/uncomment whichever section you want to execute.

# ---------- Part A: built-in components (simplest) ----------
# sim_A = run_builtin(trunc=63, run_days=200, output=true)

# ---------- Part B: custom forcing, drag, and diagnostics ----------
sim_B, stats = run_custom(trunc=63, run_days=300, output=true)

# ---------- Inspect output ----------
# SpeedyWeather writes a NetCDF file into the `run_XXXXXX` directory.
# You can load it with NCDatasets.jl:
#
#   using NCDatasets
#   ds = NCDataset("run_000001/output.nc")
#   ζ  = ds["vor"][:, :, :, :]   # vorticity on the grid
#   close(ds)
#
# Or view the simulation prognostic variables directly:
#
#   vor = sim_B.prognostic_variables.layers[1].timesteps[1].vor
#   # This is a LowerTriangularMatrix of spectral coefficients.

# ─────────────────────────────────────────────────────────────────────────────
# NOTES ON PHYSICAL PARAMETER CHOICES
# ─────────────────────────────────────────────────────────────────────────────
#
# trunc = 63 (T63, ≈200 km):
#   Good balance of speed and a resolved inertial range.  Increase to T127
#   for a wider range (at ~8× computational cost with Float32).
#
# Forcing band ℓ ∈ [8, 15]:
#   Injects energy at scales λ ~ 2πa/ℓ ≈ 4000–8000 km.  The inverse cascade
#   carries energy up to ℓ ~ 1 (planetary scale) while enstrophy cascades
#   down to the dissipation wavenumber.
#
# σ_forcing ≈ 1e-11 s⁻²:
#   Produces mid-latitude flow with U ~ 10–30 m/s after spinup.
#   Scale as U_target / (a · τ_forcing) if you want a different amplitude.
#
# τ_forcing = 2 days:
#   Faster than the eddy turnover time ensures the forcing is effectively
#   δ-correlated compared to the flow dynamics.
#
# τ_drag = 20 days (large-scale), only ℓ ≤ 4:
#   Provides a gentle energy sink at planetary scales.  Making it too strong
#   (< 5 days) suppresses large-scale jets; too weak (> 50 days) allows
#   runaway energy accumulation at wavenumber 1.
#
# Hyper-diffusion power = 4  (∇⁸):
#   Very scale-selective; nearly invisible for ℓ < trunc/2 but rapidly
#   damps modes near the truncation limit.  This mimics an inertial range
#   with a clean spectral downscale cascade of enstrophy.
#
# Spinup:
#   The system typically reaches a statistical steady state after O(100) days.
#   Discard the first ~50–100 days of output before computing statistics.
#
# Checking for steady state:
#   Plot KE vs time from the TurbulenceStats callback.  The system is in
#   steady state when KE fluctuates around a well-defined mean with no trend.
