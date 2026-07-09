# Attempt to reproduce the results of Williams 1978
using SpeedyWeather, RingGrids, SpeedyTransforms, UnicodePlots, LowerTriangularArrays
import NCDatasets as NC
using JLD2: jldopen
import Graphs
using Printf: @sprintf
using Statistics: mean
import Random
using Infiltrator: @infiltrate
using CairoMakie

include("configs_primitivedry.jl")
include("iofuns.jl")

# Essentially we're running two of what will become "Ensemble" instances here

# --------- To go in a higher-level generic class method ----
abstract type AbstractAlgoParams end
abstract type AbstractMemberFDIC end # forcing, directories, and initial condition
abstract type AbstractScorecard end # performance
abstract type AbstractPhysicsParams end # the underlying simulation 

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

function read_ensemble_scores(rootdir::String)
    ens = jldopen(joinpath(rootdir, "ensemble.jld2"), "r") do f
        return f["ens"] # TODO maybe serialize 
    end
    scores = jldopen(joinpath(rootdir, "scorecard.jld2"), "r") do f
        return f["scores"] # TODO maybe serialize 
    end
    return ens, scores
end

function write_ensemble(ens::Ensemble, rootdir::String)
    jldopen(joinpath(rootdir, "ensemble.jld2"), "w") do f
        f["ens"] = ens # TODO maybe serialize 
    end
end

function enssize(ens::Ensemble); return length(ens.memlist); end # overloads the size method

function extend_ensemble!(ens::Ensemble, scores::AbstractScorecard, algpar::AbstractAlgoParams, physpar::AbstractPhysicsParams)
    return error("Every subtype of Ensemble needs a function extend_ensemble!")
end

# ------ For convenience ---------
const Ornt{T}=Union{T,Nothing}

# ------- for the DS "algorithm" ----------------

struct DSParams{TT<:Integer} <: AbstractAlgoParams
    init_time::TT
    chunk_duration::Ref{TT} # units in quarter-days. total length of trajectory wll be duration+1
end

# -------- For the joint combination of (Held-Suarez & DS)

mutable struct HeldSuarezDSScorecard <: AbstractScorecard
    # some notion of statistical convergence for the long simulation, or the number of blocks, or something that dictates how much it should be extended
    Nmem::Unsigned
end
function write_scorecard(scores::AbstractScorecard, rootdir::String)
    jldopen(joinpath(rootdir, "scorecard.jld2"), "w") do f
        f["scores"] = scores # TODO maybe serialize 
    end
end

struct HeldSuarezFDIC{NF<:Real} <: AbstractMemberFDIC
    # For files, "<file,dir>path" means with respect to ens.root. "<file,dir>" is just the bare filename 
    init_cond_filepath::Union{Nothing,String} # filename to restart from or 
    output_dirpath::String # also contains other ensemble members
    run_prefix::String
    id::String
    run_number::Int64
    pert::NF # TODO make this more sophisticated
    history_filename::String
end
function get_run_filepath(fdic::HeldSuarezFDIC)
    return joinpath(fdic.output_dirpath, @sprintf("%s%s_%d", fdic.run_prefix, fdic.id, fdic.run_number))
end
function netcdf_output_args(fdic::HeldSuarezFDIC)
    return (;
            output = true,
            path = fdic.output_dirpath, 
            run_prefix = fdic.run_prefix,
            id = fdic.id,
            run_number = fdic.run_number,
            run_digits = 1 + floor(Int, log10(fdic.run_number))
           )
end

            


# -------- For the Held-Suarez SpeedyWeather model -----------


Base.@kwdef struct HeldSuarezParams{NF<:Real} <: AbstractPhysicsParams 
    # physical settings for the model. No Speedy types here, but rather keys that specify 
    trunc::Integer = 31 # total wavenumber in spherical harmonics 
    nlayers::Integer = 8
    drag_timescale_days::NF = 1.0  # in the same units as the fun
    diffusion_timescale_days::NF = 1.0/6
    diffusion_timescale_div_days::NF = 1.0/24
    horizontal_diffusion_power::NF = 4.0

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

function slice_timeseries(NF::Type{<:Real}, dsfiles::Vector{String}, vblname::String, dimsel::Dict{String,<:Integer})
    Vsegs = Vector{Vector{NF}}([])
    for i = 1:length(dsfiles)
        newslice = slice(dsfiles[i], vblname, dimsel; dimsout=["time"],dropdims=true)
        if i>1; @assert Vsegs[i-1][end]==newslice[1]; end
        push!(Vsegs, newslice[2:end])
    end
    Vconcat = reduce(vcat, Vsegs)
    return Vconcat 
end


function slice(
        ds::NC.NCDataset, 
        vblname::String, 
        dimsel::Dict{String,<:Integer},
        ; 
        dimsout::Union{Nothing,Vector{String}}=nothing,
        dropdims::Bool=false,
    )
    dimsin = NC.dimnames(ds[vblname])
    @assert isnothing(dimsout) || length(dimsout)==length(dimsin)-length(dimsel)*dropdims
    idx = Vector{Union{Int64,UnitRange{Int64}}}([1:ds.dim[dimname] for dimname=dimsin])
    for (dimname,dimval) in dimsel
        i_dim = findfirst(==(dimname), dimsin)
        idx[i_dim] = dropdims ? dimval : dimval:dimval
    end
    dssliced = ds[vblname][idx...]
    dimssliced = dropdims ? setdiff(dimsin, keys(dimsel)) : dimsin 
    # permute  dimensions if necessary 
    if !isnothing(dimsout)
        perm = collect(1:ndims(dssliced))
        for (i_dim,dimname) in enumerate(dimsout)
            perm[i_dim] = findfirst(==(dimname), dimssliced)
        end
        dssliced = permutedims(dssliced, perm)
    end
    return dssliced
end
    



function plot_surftemp_map(historyfile::String, imgfile::String; ax_kwargs::Ornt{NamedTuple}=nothing, hm_kwargs::Ornt{NamedTuple}=nothing)
    if isnothing(ax_kwargs); ax_kwargs = (;); end
    if isnothing(hm_kwargs); hm_kwargs = (;); end
    surftemp,lons,lats = NC.NCDataset(historyfile,"r") do ds
        i_layer = ds.dim["layer"] # very last layer 
        surftemp = slice(ds, "temp", Dict("layer"=>i_layer,"time"=>1); dimsout=["lon","lat"], dropdims=true)
        lons = ds["lon"][:]
        lats = ds["lat"][:]
        return surftemp,lons,lats
    end
    fig = Figure(size=(400,300))
    lout = fig[1,1] = GridLayout()
    ax = Axis(lout[1,1], xlabel="Longitude", ylabel="Latitude", title="Surface temperature"; ax_kwargs...)
    heatmap!(ax, lons, lats, surftemp; colormap=:coolwarm, hm_kwargs...)
    save(imgfile, fig)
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
    taproot = s->joinpath(ens.rootdir, s)
    Nmem = enssize(ens)
    # all filenames should be relative to the ens.rootdir path 
    init_cond_filepath = Nmem==0 ? nothing : get_run_filepath(ens.memlist[Nmem].fdic)
    fdic = HeldSuarezFDIC{NF}(
                              init_cond_filepath,
                              taproot("traj"),
                              "mem",
                              "",
                              Nmem+1,
                              NF(0), 
                              "history.nc",
                             )
    icargs = Nmem==0 ? (;) : (; initial_conditions=StartFromFile(; run_folder=get_run_filepath(ens.memlist[Nmem].fdic)))

    model = PrimitiveDryModel(spectral_grid; model_const_kwargs..., icargs...)

    model.output.interval = Second(hspar.dt_output_seconds)
    model.output.overwrite = true
    model.output.path = fdic.output_dirpath
    model.output.run_prefix = fdic.run_prefix
    model.output.run_number = fdic.run_number
    model.output.run_digits = 1 + floor(Int, log10(fdic.run_number))
    init_time = dspar.init_time + (Nmem == 0 ? 0 : ens.memlist[Nmem].init_time+ens.memlist[Nmem].duration) 
    mkpath(fdic.output_dirpath)
    sim = initialize!(model; time=time_origin(hspar) + model.output.interval * init_time)
    run!(sim; period=model.output.interval*dspar.chunk_duration[], output=true)

    # Update all the databases 
    newmem = EnsembleMember(init_time, dspar.chunk_duration[], fdic)
    push!(ens.memlist, newmem)
    Graphs.add_vertex!(ens.famtree)
    Graphs.add_edge!(ens.famtree, Nmem, Nmem+1)
    scores.Nmem += 1

    write_ensemble(ens, ens.rootdir)
    write_scorecard(scores, ens.rootdir)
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
                             "DS_run" =>          0,
                             "DS_plot" =>         1, # TODO more slices of the DS 
                             "branch" =>          0,
                            )

    overwrite = false 

    rootdir = joinpath("/net/scratch/jfinkel/resemble/primitivedry","2026-07-03","1","DS")
    mkpath(rootdir)
    plotdir = joinpath(rootdir,"plot")
    mkpath(plotdir)
    NF = Float32
    TT = Int64
    hspar = HeldSuarezParams{NF}()
    if isfile(joinpath(rootdir, "ensemble.jld2")) && (!overwrite)
        ens,scores = read_ensemble_scores(rootdir)
    else
        ens = Ensemble(TT, rootdir)
        scores = HeldSuarezDSScorecard(Int64(0))
    end
    dspar = DSParams{TT}(2*4, 20*4) # start 2 days after the time origin, and run each chunk for 20 days 



    # -------------------- DS ----------------------------------
    if todo["DS_run"]
        while enssize(ens) < 12
            extend_ensemble!(ens, scores, dspar, hspar)
        end
    end
    if todo["DS_plot"]
        Nmem = enssize(ens)
        mem = ens.memlist[Nmem]
        history_file = joinpath(get_run_filepath(mem.fdic), "output.nc")
        plot_surftemp_map(history_file, joinpath(plotdir,@sprintf("surftemp_mem%d.png", Nmem)))
    end
    # -------------------------------------------------------------
    #
    # ------------------- Branching -----------------------------
    if todo["branch"]
    end
end


#main()
