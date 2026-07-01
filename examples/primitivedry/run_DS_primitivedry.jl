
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
abstract struct AbstractMemberFDIC end # forcing, directories, and initial condition
abstract struct AbstractScorecard end # performance
abstract struct AbstractPhysicsParams end # the underlying simulation 

function get_timespan(fdic::AbstractMemberFDIC)
    return error("Every subtype of AbstractMemberFDIC needs a function get_timespan to return Duration and Initial Conditions. This rule applies to fdic, which is of type $(typeof(fdic)).")
end

struct EnsembleMember{TT<:Integer}
    # TT is the time type 
    init_time::TT
    duration::TT
    fdic::AbstractMemberFDIC 
end

struct Ensemble{TT<:Integer}
    rootdir::String
    memlist::Vector{EnsembleMember{TT}}
    famtree::Graphs.DiGraph
    function Ensemble(::Type{TT}, rootdir::String) where TT<:Integer
        memlist = Vector{EnsembleMember{TT}}([])
        famtree = Graphs.SimpleDiGraph(0)
        return new{TT}(rootdir, memlist, famtree)
    end
end

function size(ens::Ensemble); return length(ens.memlist); end # overloads the size method

function extend_ensemble!(ens::Ensemble, scores::AbstractScorecard, algpar::AbstractAlgoParams, physpar::AbstractPhysicsParams)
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

struct HeldSuarezFDIC{NF<:Real} <: AbstractMemberFDIC
    init_cond_file::Union{Nothing,String} # filename to restart from or 
    pert::NF # TODO make this more sophisticated
    run_folder::String
    term_cond_file::String
end


# -------- For the Held-Suarez SpeedyWeather model -----------


Base.@kwdef struct HeldSuarezParams{NF} where {NF<:Real} <: AbstractPhysicsParams 
    # physical settings for the model. No Speedy types here, but rather keys that specify 
    trunc::Unsigned = 21 # total wavenumber in spherical harmonics 
    nlayers::Unsigned = 10
    drag_timescale_days::NF = 0.1  # in the same units as the fun
    diffusion_timescale_days::NF = 1.0
    diffusion_timescale_div_days::NF = 1.0
    horizontal_diffusion_power::Integer = 4

    # Time unit that multiplies timestamps in the DS 
    dt_output_seconds::Integer = 6 * 3600
    # Time unit for stepping
    dt_at_T31_seconds::Integer = 2400
    # time origin with respect to which the DSParams init_time is measured 
    origin_year::Integer = 2012
    origin_month::Integer = 12
    origin_day::Integer = 21
end
function NFof(hspar::HeldSuarezParams{NF}) where NF; return NF; end
function time_origin(hspar::HeldSuarezParams)
    return DateTime(hspar.origin_year, hspar.origin_month, hspar.origin_day)
end

function extend_ensemble!(ens::Ensemble, scores::HeldSuarezDSScorecard, dspar::DSParams{TT}, hspar::HeldSuarezParams{NF}) where {TT<:Integer,NF<:Real}
    # Collect the arguments the remain unchanged 
    spectral_grid = SpectralGrid(trunc=hspar.trunc, nlayers=hspar.nlayers, Grid=FullGaussianGrid, dealiasing=3)
    spectrans = SpectralTransform(spectral_grid)
    planet = Earth(NF; daily_cycle=false, axial_tilt=0, seasonal_cycle=false, )
    orography = NoOrography(spectral_grid)
    time_stepping = Leapfrog(spectral_grid; Δt_at_T31=Second(hspar.dt_at_T31_seconds))
    model_const_kwargs = (; 
                          forcing=HeldSuarez(spectral_grid), 
                          dynamics_only=true,
                          planet=planet,
                          time_stepping=time_stepping, 
                          orography=orography, 
                          drag=LinearDrag(
                                          spectral_grid;
                                          time_scale=Day(hspar.drag_timescale_days), 
                                         ),
                          horizontal_diffusion=HyperDiffusion(
                                                              spectral_grid;
                                                              time_scale=Day(hspar.diffusion_timescale_days), 
                                                              time_scale_div=Day(hspar.diffusion_timescale_div_days),
                                                              power=hspar.horizontal_diffusion_power,
                                                              power_stratosphere=hspar.horizontal_diffusion_power,
                                                             ),
                         )
    # If no members yet, warm-start 
    Nmem = size(ens)
    run_folder = joinpath(rootdir,"runs",@sprintf("mem_%d", Nmem+1))
    term_cond_file = "restart.jld2"
    pert = NF(0.0)
    fdic = HeldSuarezFDIC{NF}(Nmem==0 ? nothing : ens.memlist[Nmem].fdic.term_cond_file,
                              pert, run_folder, term_cond_file)

    if Nmem == 0
        fdic = HeldSuarezFDIC{NF}(nothing,pert,run_folder,restart_filename)
        kwargs = (; time_stepping=time_stepping, model_const_kwargs...)
        model = PrimitiveDryModel(spectral_grid; kwargs...)
    else
        fdic = HeldSuarezFDIC((; run_folder=ens.memlist[Nmem].fdic.dirout, 
        model = PrimitiveDryModel(
                                  spectral_grid; 
                                  time_stepping=time_stepping,
                                  model_const_kwargs..., 
                                  initial_conditions=StartFromFile(; run_folder=ens.memlist[Nmem].dirout, filename="restart.jld2")
                                 )
    end
    model.output.output_dt = Second(hspar.dt_output_seconds)
    model.output.overwrite = true
    model.output.path = ens.dirout
    model.output.run_prefix = "mem"
    model.output.run_number = size(ens) + 1
    init_time = dspar.init_time + (Nmem == 0 ? 0 : ens.memlist[Nmem].init_time+ens.memlist[Nmem].duration) 
    sim = initialize!(model; time=time_origin(hspar) + model.output.output_dt * init_time)
    run!(sim, period=model.output.output_dt*dspar.chunk_duration[], output=true)
    newmem = EnsembleMember(init_time, dspar.chunk_duration[], dirout, fdic)
    push!(ens.memlist, newmem)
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
                             "DS" =>              0,
                             "branch" =>          0,
                            )

    rootdir = joinpath("/net/scratch/jfinkel/resemble/primitivedry","2026-07-01","1")
    mkpath(rootdir)
    NF = Float32
    TT = Int64
    hspar = HeldSuarezParams{NF}(dir)
    ens = Ensemble(TT, rootdir)
    scores = HeldSuarezDSScorecard(Int64(0))
    dspar = DSParams{TT}(2*4, 20*4) # start 2 days after the time origin, and run each chunk for 20 days 

    # -------------------- DS ----------------------------------
    if todo["DS"]
        extend_ensemble!(ens, scores, dspar, hspar)
    end
    # -------------------------------------------------------------
    #
    # ------------------- Branching -----------------------------
    if todo["branch"]
    end
end


#main()
