using SpeedyWeather, RingGrids, SpeedyTransforms, UnicodePlots, LowerTriangularArrays
import NCDatasets as NC
using JLD2: jldopen
import Graphs
using Printf: @sprintf
using Statistics: mean, quantile
import Random
using Infiltrator: @infiltrate
using CairoMakie
import Dates

include("../../src/ModAlgEns.jl")
include("./HeldSuarez.jl")
# --------- For the RestartTest algorithm --------
struct HeldSuarezRSTParams{TT<:Integer} <: AbstractAlgoParams
    init_time::TT
    chunk_durations::NTuple{2,TT} 
end


mutable struct HeldSuarezRSTScorecard <: AbstractScorecard
    # some notion of statistical convergence for the long simulation, or the number of blocks, or something that dictates how much it should be extended
    Nmem::Unsigned
end


function run_restart_test()
    # Run two independent simulations of same initial conditions and same length, but splitting it into two chunks in the second simulation. Do they match? 
    # First question for design: should I make a whole new algorithm for this, or just put together two DS's? Maybe there should be a compositionality between Algorithms. 
    todo = Dict{String,Bool}(
                             "run" =>       1,
                             "plot" =>      1,
                            )
    NF = Float32
    TT = Int64

    rootdir = joinpath("/net/scratch/jfinkel/resemble/primitivedry","2026-07-12","1","RestartTest")
    overwrite = true
    mkpath(rootdir)
    plotdir = joinpath(rootdir,"plot")
    mkpath(plotdir)

    hspar = HeldSuarezParams{NF}()
    if isfile(joinpath(rootdir, "ensemble.jld2")) && (!overwrite)
        ens,scores = read_ensemble_scores(rootdir)
    else
        ens = Ensemble(TT, rootdir)
        scores = HeldSuarezRSTScorecard(Int64(0))
    end
    rstpar = HeldSuarezRSTParams{TT}(2*4, (1*4,2*4)) # start 2 days after the time origin, and run each chunk for 20 days 
    if todo["run"]
        while enssize(ens) < 4
            extend_ensemble!(ens, scores, rstpar, hspar)
        end
    end
    if todo["plot"]
        Nmem = enssize(ens)
        lon,lat,layer = 180,45,hspar.nlayers
        dimsel = Dict{String,NF}("lon"=>lon,"lat"=>lat,"layer"=>layer)
        historyfiles = collect(map(m->joinpath(get_run_filepath(ens.memlist[m].fdic), "output.nc"), 1:Nmem))
        temp_branch1,time_branch1 = slice_timeseries(NF, historyfiles[1:1], "temp", dimsel; use_vsel=true)
        temp_branch2,time_branch2 = slice_timeseries(NF, historyfiles[2:3], "temp", dimsel; use_vsel=true)
        temp_branch3,time_branch3 = slice_timeseries(NF, historyfiles[4:4], "temp", dimsel; use_vsel=true)
        time_branch3 = vcat(-99*ones(Integer, rstpar.chunk_durations[1]), time_branch3)
        temp_branch3 = vcat(-99*ones(NF, rstpar.chunk_durations[1]), temp_branch3)
        temps = hcat(temp_branch1,temp_branch2,temp_branch3)
        times = hcat(time_branch1,time_branch2,time_branch3)
        println("t1,t2,t3")
        display(times)
        println("T1,T2,T3")
        display(temps)
    end
end
function extend_ensemble!(ens::Ensemble, scores::HeldSuarezRSTScorecard, rstpar::HeldSuarezRSTParams{TT}, hspar::HeldSuarezParams{NF}) where {TT<:Integer,NF<:Real}
    Nmem = enssize(ens)
    restarting = (Nmem == 2)
    (; spectral_grid, spectrans, planet, orography, time_stepping, model_const_kwargs) = held_suarez_model_setup(hspar, !restarting)
    taproot = s->joinpath(ens.rootdir, s)
    init_cond_filepath,icargs,init_time,duration = let
        if (Nmem == 0) 
            nothing,(;),rstpar.init_time,sum(rstpar.chunk_durations) 
        elseif (Nmem == 1) 
            nothing,(;),rstpar.init_time,rstpar.chunk_durations[1]
        elseif (Nmem == 2)
            (
             get_run_filepath(ens.memlist[2].fdic), 
             (; initial_conditions=StartFromFile(; run_folder=get_run_filepath(ens.memlist[Nmem].fdic))),
             rstpar.chunk_durations[1],
             rstpar.chunk_durations[2],
            )
        elseif (Nmem == 3) # for the 4th, run it in two chunks with no restart 
            nothing,(;),rstpar.init_time,sum(rstpar.chunk_durations) 
        end
    end
    fdic = HeldSuarezFDIC{NF}(
                              init_cond_filepath,
                              taproot("traj"),
                              "mem",
                              "",
                              Nmem+1,
                              zeros(NF,0), 
                              "history.nc",
                             )
    model = PrimitiveDryModel(spectral_grid; model_const_kwargs..., icargs...)

    model.output.interval = Second(hspar.dt_output_seconds)
    model.output.overwrite = true
    model.output.path = fdic.output_dirpath
    model.output.run_prefix = fdic.run_prefix
    model.output.run_number = fdic.run_number
    model.output.run_digits = 1 + floor(Int, log10(fdic.run_number))
    mkpath(fdic.output_dirpath)
    sim = initialize!(model; time=time_origin(hspar) + model.output.interval * init_time)
    if Nmem == 0
        run!(sim; period=model.output.interval*sum(rstpar.chunk_durations), output=true)
    elseif Nmem == 1
        run!(sim; period=model.output.interval*rstpar.chunk_durations[1], output=true)
    elseif Nmem == 2
        run!(sim; period=model.output.interval*rstpar.chunk_durations[2], output=true)
    elseif Nmem == 3
        run!(sim; period=model.output.interval*rstpar.chunk_durations[1], output=false)
        sim.model.time_stepping.start_with_euler = false
        run!(sim; period=model.output.interval*rstpar.chunk_durations[2], output=true)
    end

    # Update all the databases 
    newmem = EnsembleMember(init_time, duration, fdic)
    push!(ens.memlist, newmem)
    Graphs.add_vertex!(ens.famtree)
    if Nmem==2; Graphs.add_edge!(ens.famtree, Nmem, Nmem+1); end
    scores.Nmem += 1

    write_ensemble(ens, ens.rootdir)
    write_scorecard(scores, ens.rootdir)
end



