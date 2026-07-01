
# Attempt to reproduce the results of Williams 1978
using SpeedyWeather, RingGrids, SpeedyTransforms, UnicodePlots, LowerTriangularArrays
import NCDatasets as NC
using JLD2: jldopen
import Graphs
using Printf: @sprintf
using Statistics: mean
import Random
using Infiltrator: @infiltrate

include("configs_primitivedry.jl")
include("iofuns.jl")

# Essentially we're running two of what will become "Ensemble" instances here

# --------- To go in a higher-level generic class method ----
abstract struct AbstractAlgoParams end
abstract struct AbstractMemberFDIC end # forcing, duration, and initial condition
abstract struct AbstractScorecard end # performance

function get_timespan(fdic::AbstractMemberFDIC)
    return error("Every subtype of AbstractMemberFDIC needs a function get_timespan to return Duration and Initial Conditions. This rule applies to fdic, which is of type $(typeof(fdic)).")
end

struct EnsembleMember{TT<:Integer}
    # TT is the time type 
    init_time::TT
    duration::unsigned(TT)
    dirout::String
    fdic::AbstractMemberFDIC 
end

struct Ensemble{TT<:Integer}
    memlist::Vector{EnsembleMember{TT}}
    famtree::Graphs.DiGraph
end
function size(ens::Ensemble); return length(ens.memlist); end # overloads the size method

function extend_ensemble!(ens::Ensemble, scores::AbstractScorecard, algpar::AbstractAlgoParams)
    return error("Every subtype of Ensemble needs a function extend_ensemble!")
end

# ------- for the DS "algorithm" ----------------

struct DSParams{TT<:Integer} <: AbstractAlgoParams
    init_time::TT
    chunk_duration::Ref{unsigned(TT)} # units in quarter-days. total length of trajectory wll be duration+1
end

# -------- For the joint combination of (Held-Suarez & DS)

mutable struct HeldSuarezDSScorecard <: AbstractScorecard
    # some notion of statistical convergence for the long simulation, or the number of blocks, or something that dictates how much it should be extended
    Nmem::Unsigned
end

# -------- For the Held-Suarez SpeedyWeather model -----------


Base.@kwdef struct HeldSuarezParams{NF} where NF<:Real
    # physical settings for the model. No Speedy types here, but rather keys that specify 
    trunc::Unsigned = 21 # total wavenumber in spherical harmonics 
    nlayers::Unsigned = 10
    drag_timescale_days::NF = 0.1  # in the same units as the fun
    diffusion_timescale_days::NF = 1.0
    diffusion_timescale_div_days::NF = 1.0
    horizontal_diffusion_power::Integer = 4

    # Time unit that multiplies timestamps in the DS 
    output_dt_seconds::Integer = 6 * 3600
    # Time unit for stepping
    dt_at_T31_seconds::Integer = 2400
    # time origin with respect to which the DSParams init_time is measured 
    origin_year::Integer = 2012
    origin_month::Integer = 12
    origin_day::Integer = 21
end
function NFof(hspar::HeldSuarezParams{NF}) where NF; return NF; end

function extend_ensemble!(ens::Ensemble, scores::HeldSuarezDSScorecard, hspar::HeldSuarezParams, dspar::DSParams{TT}) where TT<:Integer
    # If no members yet, warm-start 
    time_stepping = Leapfrog(spectral_grid; Δt_at_T31=Second(hspar.dt_at_T31_seconds))
    spectral_grid = SpectralGrid(trunc=hspar.trunc, nlayers=hspar.nlayers, Grid=FullGaussianGrid, dealiasing=3)
    spectrans = SpectralTransform(spectral_grid)
    orography = NoOrography(spectral_grid)
    if size(ens) == 0
        model = PrimitiveDryModel(
                                  spectral_grid; 
                                  time_stepping=time_stepping,
                                  model_const_kwargs...
                                 )
    else
        model = PrimitiveDryModel(
                                  spectral_grid; 
                                  time_stepping=time_stepping,
                                  model_const_kwargs..., 
                                  initial_conditions=StartFromFile(; run_folder=joinpath(dir_output_data,@sprintf("mem_%04d", num_previous_members)), filename="restart.jld2")
                                 )
    end

    model.output.output_dt = Second(24 * 3600)



function configure_runchunk_DS(ens::EnsembleDS,)
    time_stepping = Leapfrog(spectral_grid; Δt_at_T31=Second(2400))
    if ens.Nmem == 0
        model = PrimitiveDryModel(
                                  spectral_grid; 
                                  time_stepping=time_stepping,
                                  model_const_kwargs...
                                 )
    else
        model = PrimitiveDryModel(
                                  spectral_grid; 
                                  time_stepping=time_stepping,
                                  model_const_kwargs..., 
                                  initial_conditions=StartFromFile(; run_folder=joinpath(dir_output_data,@sprintf("mem_%04d", num_previous_members)), filename="restart.jld2")
                                 )
    end
    model.output.output_dt = Second(24 * 3600)
    model.output.overwrite = true
    model.output.path = dir_output_data
    model.output.run_prefix = "mem"
    model.output.run_number = num_previous_members + 1
    #set!(model.time_stepping, Δt=Minute(10))
end



function configure_model(spectral_grid, model_const_kwargs::NamedTuple, init_time::NamedTuple, dir_output_data::String, chunk_duration_DS::Integer)
    sim = initialize!(model; time=DateTime(init_time.year, init_time.month, init_time.day) + Day(num_previous_members*chunk_duration_DS))
    return model,sim
end


# ----------------------------------------------------
function get_L2_norm(F::LowerTriangularArray{NF},layer::Integer) where NF<:Number
    trunc = size(F[:,:,layer], 2, as=Matrix) - 1
    F_L2::NF = 0
    for ell=0:trunc
        for m=0:ell
            F_L2 += (m==0 ? 1 : 2)*abs2(F[ell+1,m+1,layer])
        end
    end
    F_L2 /= (4*pi)
    return F_L2
end




function main()
    #pert_wavenumber_mer, pert_wavenumber_zon = kpert, kpert
    todo = Dict{String,Bool}(
                             "DS" =>              1,
                             "branch" =>           0,
                            )

    (;
     NF,
     trunc, 
     nlayers,
     diffusion_timescale,
     drag_timescale,
    ) = get_sim_params()
    (;
     rngseed, 
     chunk_duration_DS,
     num_chunks_DS,
     init_time,
     param_string, 
     dir_output_base,
     dir_output,
     dir_output_data,
     dir_output_plots
    ) = get_DS_params()
    
    # ---------------- Constant shared configurations ------------------------------------
    spectral_grid = SpectralGrid(trunc=trunc, nlayers=nlayers, Grid=FullGaussianGrid, dealiasing=3)
    spectrans = SpectralTransform(spectral_grid)
    # ------------------- Baseline model (for postprocessing, too) ---------
    orography = NoOrography(spectral_grid) #EarthOrography(spectral_grid)
    planet = Earth(NF; daily_cycle=false, axial_tilt=0, seasonal_cycle=false, )
    horizontal_diffusion = HyperDiffusion(spectral_grid; time_scale=Day(diffusion_timescale), time_scale_div=Day(diffusion_timescale), power=4)
    model_const_kwargs = (;
                          forcing = HeldSuarez(spectral_grid),
                          drag = LinearDrag(spectral_grid, time_scale=Day(drag_timescale)),
                          dynamics_only = true,
                          planet = planet, 
                          orography = orography,
                          horizontal_diffusion = horizontal_diffusion,
                         )
    sim_kwargs = (; time=DateTime(init_time.year, init_time.month, init_time.day))
    # ------------------------------------------------------
    
    # -------------------- DS ----------------------------------
    if todo["DS"]
        run_another = true
        while run_another
            model,sim = configure_model(spectral_grid, model_const_kwargs, init_time, dir_output_data, chunk_duration_DS)
            run_another = (model.output.run_number <= num_chunks_DS)
            # ------ run the simulation ----------
            run_another && run!(sim, period=Day(chunk_duration_DS), output=true)
            # TODO wrte out a handy auxiliary metadata file that would allow  
            GC.gc()
        end
    end
    # -------------------------------------------------------------
    #
    # ------------------- Branching -----------------------------
    if todo["branch"]
    end
end


#main()
