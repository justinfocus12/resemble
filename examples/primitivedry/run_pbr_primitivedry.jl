# PBR for periodic branching

using SpeedyWeather, RingGrids, SpeedyTransforms, UnicodePlots, LowerTriangularArrays
import NCDatasets as NC
using JLD2: jldopen
using Printf: @sprintf
import Random
using Infiltrator: @infiltrate

include("config_pbr_primitivedry.jl")
include("iofuns.jl")

# ------- To perturb a simulation at a particular time, impose a custom forcing ---
struct ImpulsivePerturbationPlusHeldSuarez{NF} <: SpeedyWeather.AbstractForcing
    # Baseline Held-Suarez forcing
    held_suarez_forcing::HeldSuarez
    wavenumber_total::Integer
    wavenumber_zonal::Integer
    sigma_level::Integer
    rng::Ref{Random.MersenneTwister}
    # Only perturb the phase, which removes any need to choose magnitudes arbitrarily 
    pert_timings::Array{DateTime}
    num_perts_finished::Ref{Integer}
end

struct CompositeForcing{NF} <: SpeedyWeather.AbstractForcing
    # Amalgamate Held-Suarez, impulsive, sponge, time-continuous stochastic, and whatever else 
    # TODO 
end

function construct_ipphs_onebranch(spectral_grid, wavenumber_total, wavenumber_zonal, sigma_level, rngseed, init_cond_file)
    # simplest version: of a perturbation to drive a single branch off of a single whorl  
    held_suarez_forcing = HeldSuarez(spectral_grid)
    rng = Ref(Random.MersenneTwister(rngseed))
    whorl_time = jldopen(init_cond_file, "r") do icf
        return icf["variables.prognostic"].clock.time
    end
end

function SpeedyWeather.initialize!(
        ipphs::ImpulsivePerturbationPlusHeldSuarez,
        model::AbstractModel,
    )
    # Baseline Held-Suarez part
    SpeedyWeather.initialize!(ipphs.held_suarez_forcing, model)
    # Impulsive part 
end

function SpeedyWeather.forcing!(
        vars::Variables,
        ipphs::ImpulsivePerturbationPlusHeldSuarez,
        lf::Integer,
        model::AbstractModel,
    )
    # Call the Held-Suarez forcing first
    SpeedyWeather.forcing!(vars, ipphs.held_suarez_forcing, lf, model)
    
    # Call the impulsive forcing if the time is right 
    if ipphs.num_perts_finished[] < length(ipphs.pert_timings)
        if vars.prognostic.clock.time <= ipphs.pert_timings[ipphs.num_perts_finished[]+1] <= vars.prognostic.clock.time + Second(model.time_stepping.Δt_sec)
            vars.tendencies.vorticity[forcing.wavenumber_total+1, forcing.wavenumber_zonal+1, forcing.sigma_level] *= exp(2pi*1im * rand(forcing.rng[], Float64)) 
            ipphs.num_perts_finished[] += 1
        end
    end
end

#
# ---------------------------------------------------------------------------------

function main()
    todo = Dict{String,Bool}(
                             "pbr" =>        1,
                            )
    (;
     NF,
     trunc,
     nlayers,
     diffusion_timescale,
     drag_timescale,
    ) = get_sim_params()
    (;
     init_cond_filename,
     inter_whorl_duration,
     branch_duration,
     num_branches_per_whorl,
     num_whorls,
     rngseed,
     dir_output_base,
     dir_output,
     dir_output_data,
     dir_output_plots
    ) = get_pbr_params()
    
    # ---------------- Constant shared configurations ------------------------------------
    spectral_grid = SpectralGrid(trunc=trunc, nlayers=nlayers, Grid=FullGaussianGrid, dealiasing=3)
    spectrans = SpectralTransform(spectral_grid)
    # ------------------- Baseline model (for postprocessing, too) ---------
    orography = NoOrography(spectral_grid) #EarthOrography(spectral_grid)
    planet = Earth(NF; daily_cycle=false, axial_tilt=0, seasonal_cycle=false, )
    horizontal_diffusion = HyperDiffusion(spectral_grid; time_scale=Day(diffusion_timescale), time_scale_div=Day(diffusion_timescale), power=4)
    model_const_kwargs = (;
                          forcing = ImpulsivePerturbationPlusHeldSuarez(spectral_grid),
                          drag = LinearDrag(spectral_grid, time_scale=Day(drag_timescale)),
                          dynamics_only = true,
                          planet = planet, 
                          orography = orography,
                          horizontal_diffusion = horizontal_diffusion,
                         )
    sim_kwargs = (; time=DateTime(init_time.year, init_time.month, init_time.day))

