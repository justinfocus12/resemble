using SpeedyWeather, RingGrids, SpeedyTransforms, UnicodePlots, LowerTriangularArrays
import Enzyme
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
# --------- For the DifferentialTest algorithm --------
Base.@kwdef struct HeldSuarezDFParams{TT<:Integer,NF<:Real} <: AbstractAlgoParams
    init_time::TT
    duration_spinup::TT
    duration_branch::TT
    num_branches::Integer
    pert_wavenum::NTuple{2,Integer} = (5,4) # and only modify the phase, not the amplitude 
    dphase_max::NF = 1.0 # maximum change in a wavenumber as a fraction of the mean magnitude 
end


mutable struct HeldSuarezDFScorecard{NF<:Real} <: AbstractScorecard
    # some notion of statistical convergence for the long simulation, or the number of blocks, or something that dictates how much it should be extended
    dphases::Vector{Vector{NF}} # fractional phases for perturbation (numbers between 0 and 1; 0.5 means pi radians phase)
    temphists::Vector{Vector{NF}} # timeseries of some output scalar like temperature over a box 
    thists::Vector{Vector{DateTime}}
    function HeldSuarezDFScorecard{NF}() where NF<:Real
        dphases = Vector{Vector{NF}}([])
        temphists = Vector{Vector{NF}}([])
        thists = Vector{Vector{DateTime}}([])
        return new(dphases,temphists,thists)
    end
end


function extend_ensemble!(ens::Ensemble, scores::HeldSuarezDFScorecard, dfpar::HeldSuarezDFParams{TT}, hspar::HeldSuarezParams{NF}) where {TT<:Integer,NF<:Real}
    Nmem = enssize(ens)
    restarting = (Nmem > 1)
    (; spectral_grid, spectrans, planet, orography, time_stepping, model_const_kwargs) = held_suarez_model_setup(hspar, !restarting)
    taproot = s->joinpath(ens.rootdir, s)
    vdc = van_der_corput(NF, dfpar.num_branches) .- 1/2
    init_cond_filepath,icargs,init_time,duration,dphase = let
        if (Nmem == 0) 
            nothing,(;),dfpar.init_time,dfpar.duration_spinup,NF(0)
        elseif (Nmem < dfpar.num_branches+1)
            ancfolder = get_run_filepath(ens.memlist[1].fdic)
            initial_conditions = StartFromFile(; run_folder=ancfolder)
            dphase = vdc[Nmem] * dfpar.dphase_max
            println("Nmem = $(Nmem), dphase = $(dphase), dphase_max = $(dfpar.dphase_max)")
            (ancfolder, (; initial_conditions), dfpar.init_time, dfpar.duration_branch, dphase)
        else
            error()
        end
    end
    fdic = HeldSuarezFDIC{NF}(
                              init_cond_filepath,
                              taproot("traj"),
                              "mem",
                              "",
                              Nmem+1,
                              [dphase],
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
    # Prepare to calculate the observable of interest and differentiate
    dimsel = Dict("lon"=>180, "lat"=>45, "layer"=>hspar.nlayers)
    function run_with_perturbation(dph)
        iflat = flatten_index_LowerTriangularArrays(hspar.trunc, dfpar.pert_wavenum[1], dfpar.pert_wavenum[2])
        sim.variables.prognostic.pressure[iflat,2:2] .*= exp.((1im*2pi).*dph)
        run!(sim; period=model.output.interval*duration, output=true)
        tg = transform(sim.variables.prognostic.temperature[:,dimsel["layer"],2])
        tg_point = interpolate(dimsel["lon"], dimsel["lat"], tg)
        return tg_point
    end
    tg_point = run_with_perturbation(fdic.pert[1]) 
    # Update family tree
    newmem = EnsembleMember(init_time, duration, fdic)
    push!(ens.memlist, newmem)
    Graphs.add_vertex!(ens.famtree)
    if Nmem>0; Graphs.add_edge!(ens.famtree, 1, Nmem+1); end
    # Update scores
    temphist,thist = slice_timeseries(NF, [joinpath(get_run_filepath(fdic), "output.nc")], "temp", dimsel; use_vsel=true)
    push!(scores.dphases, fdic.pert)
    push!(scores.temphists, temphist)
    push!(scores.thists, thist)

    write_ensemble(ens, ens.rootdir)
    write_scorecard(scores, ens.rootdir)
end

function run_differential_test()
    # Run two independent simulations of same initial conditions and same length, but splitting it into two chunks in the second simulation. Do they match? 
    # First question for design: should I make a whole new algorithm for this, or just put together two DS's? Maybe there should be a compositionality between Algorithms. 
    todo = Dict{String,Bool}(
                             "run" =>       1,
                             "plot" =>      1,
                            )
    NF = Float32
    TT = Int64

    rootdir = joinpath("/net/scratch/jfinkel/resemble/primitivedry","2026-07-14","2","DifferentialTest")
    overwrite = true
    mkpath(rootdir)
    plotdir = joinpath(rootdir,"plot")
    mkpath(plotdir)

    hspar = HeldSuarezParams{NF}()
    if isfile(joinpath(rootdir, "ensemble.jld2")) && (!overwrite)
        ens,scores = read_ensemble_scores(rootdir)
    else
        ens = Ensemble(TT, rootdir)
        scores = HeldSuarezDFScorecard{NF}()
    end
    dfpar = HeldSuarezDFParams{TT,NF}(init_time=1*4, duration_spinup=20*4, duration_branch=5*4, num_branches=15, pert_wavenum=(5,4), dphase_max=1.0) # start 2 days after the time origin, and run each chunk for 20 days 
    if todo["run"]
        while enssize(ens) < 1 + dfpar.num_branches
            extend_ensemble!(ens, scores, dfpar, hspar)
        end
    end
    if todo["plot"]
        ens,scores = read_ensemble_scores(rootdir)
        Nt_dsc = length(scores.thists[2])
        # Timeseries of temperature function 
        fig = Figure(size=(400,300))
        lout = fig[1,1] = GridLayout()
        t0 = scores.thists[2][1]
        ax = Axis(lout[1,1]; xlabel=@sprintf("Time [days since %04d-%02d-%02d]", Dates.year(t0), Dates.month(t0), Dates.day(t0)), xlabelfont="Menlo", ylabelfont="Menlo", xticklabelfont="Menlo", yticklabelfont="Menlo")
        Nmem = enssize(ens)
        for m = 1:Nmem
            lines!(ax, (scores.thists[m] .- t0)./Day(1), scores.temphists[m])
        end
        save(joinpath(plotdir, "scores.png"), fig)
        display(reduce(hcat, scores.temphists[2:Nmem]))
        display(reduce(hcat, scores.temphists[2:Nmem]) .- scores.temphists[2])
        # Response function 
        Nrsp = 10
        tidx_rsp = round.(Integer, (1:Nrsp)./Nrsp .* Nt_dsc)
        dtemphists_alldsc = reduce(hcat, scores.temphists[2:Nmem]) .- scores.temphists[2]
        dphases_alldsc = reduce(hcat, scores.dphases[2:Nmem])
        fig = Figure(size=(300,600))
        lout = fig[1,1] = GridLayout()
        axargs(it) = (; xlabelvisible=(it==Nrsp), xticklabelsvisible=(it==Nrsp), xgridvisible=false, ygridvisible=false, xlabel="δϕ", title="Δ𝑇(45ᵒN, 180ᵒE) [ᵒC]", titlevisible=(it==1),ylabel=@sprintf("%.2f d", (scores.thists[2][tidx_rsp[it]] - t0)/Day(1)), ylabelrotation=0, xlabelfont="Menlo", ylabelfont="Menlo", xticklabelfont="Menlo", yticklabelfont="Menlo", titlefont="Menlo", limits=(extrema(dphases_alldsc), (-1,1).*maximum(abs.(dtemphists_alldsc))))
        axes = ntuple(it->Axis(lout[it,1]; axargs(it)...), Nrsp)
        for it = 1:Nrsp
            scatter!(axes[it], dphases_alldsc[1,:], dtemphists_alldsc[tidx_rsp[it],:]; color=:red)
            if it<Nrsp; rowgap!(lout, it, 0); end
        end
        linkyaxes!(axes...)
        save(joinpath(plotdir,"prt_rsp.png"), fig)


    end

end


