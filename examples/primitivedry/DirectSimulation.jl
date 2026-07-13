# Attempt to reproduce the results of Williams 1978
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

#using .ModAlgEns

# Essentially we're running two of what will become "Ensemble" instances here

# -------- For the joint combination of (Held-Suarez & DS)

mutable struct HeldSuarezDSScorecard <: AbstractScorecard
    # some notion of statistical convergence for the long simulation, or the number of blocks, or something that dictates how much it should be extended
    Nmem::Unsigned
end





function plot_timeseries_ccdf(us::Vector{<:Real}, ts::Vector{DateTime}, imgfile::String; tspan_plot::Ornt{NTuple{2,DateTime}}, ax_kwargs::Ornt{NamedTuple}=nothing)
    # String together timeseries from all the given files 
    # Plot a timeseries of surface temperature over a patch (later modify to adjust area averages)
    # plot CCDF of it 
    # To be used later for boosting illustrations 
    # histogram 
    umin,umax = extrema(us)
    if isnthing(tspan_plot)
        tspan_plot = (ts[1],ts[end])
    end
    tidx_plot = findfirst(ts .>= tspan_plot[1]-Day(1)):findlast(ts .<= tspan_plot[end]+Day(1)) 
    binlos = collect(range(umin, umax; length=31)[1:end-1])
    ccdf = mean(us .> binlos'; dims=1)[1,:]
    ccdfmin,ccdfmax = minimum(filter(>(0), ccdf)), maximum(ccdf)
    ts_day = (ts .- ts[1])./Dates.Day(1)
    ax1_kwargs = (; xgridvisible=false, ygridvisible=false, limits=((tspan_plot[2]-tspan_plot[1])/Dates.Day(1), (umin,umax)), xlabel=@sprintf("Time [days since %04d-%02d-%02d]", tspan_plot[1].year, tspan_plot[1].month, tspan_plot[1].hour))
    ax2_kwargs = (; xgridvisible=false, ygridvisible=false, limits=((ccdfmin,ccdfmax),(umin,umax)), xscale=log10, xlabel="CCDF", xticklabelrotation=pi/2)
    fig = Figure(size=(500,200))
    lout = fig[1,1] = GridLayout()
    ax1 = Axis(lout[1,1]; ax1_kwargs...)
    ax2 = Axis(lout[1,2]; ax2_kwargs...)
    lines!(ax1, ts_day[tidx_plot], us[tidx_plot]; color=:black)
    lines!(ax2, ccdf, binlos; color=:black)
    save(imgfile, fig)
end

function extend_ensemble!(ens::Ensemble, scores::HeldSuarezDSScorecard, dspar::DSParams{TT}, hspar::HeldSuarezParams{NF}) where {TT<:Integer,NF<:Real}
    # Collect the arguments that remain unchanged 
    Nmem = enssize(ens)
    (; spectral_grid, spectrans, planet, orography, time_stepping, model_const_kwargs) = held_suarez_model_setup(hspar, Nmem==0)
    # If no members yet, warm-start 
    taproot = s->joinpath(ens.rootdir, s)
    # all filenames should be relative to the ens.rootdir path 
    init_cond_filepath = Nmem==0 ? nothing : get_run_filepath(ens.memlist[Nmem].fdic)
    fdic = HeldSuarezFDIC{NF}(
                              init_cond_filepath,
                              taproot("traj"),
                              "mem",
                              "",
                              Nmem+1,
                              zeros(NF,0), 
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
    if Nmem>=1; Graphs.add_edge!(ens.famtree, Nmem, Nmem+1); end
    scores.Nmem += 1

    write_ensemble(ens, ens.rootdir)
    write_scorecard(scores, ens.rootdir)
end




# ----------------------------------------------------

function direct_simulation()
    #pert_wavenumber_mer, pert_wavenumber_zon = kpert, kpert
    todo = Dict{String,Bool}(
                             "run" =>          0,
                             "plot" =>         1, # TODO more slices of the DS 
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
    if todo["run"]
        while enssize(ens) < 12
            extend_ensemble!(ens, scores, dspar, hspar)
        end
    end
    if todo["plot"]
        Nmem = enssize(ens)
        history_files = collect(map(m->joinpath(get_run_filepath(ens.memlist[m].fdic), "output.nc"), 1:Nmem))
        plot_surftemp_map(history_files[Nmem], joinpath(plotdir,@sprintf("surftemp_mem%d.png", Nmem)))
        # Plot the full temperature timeseries and measure statistics

        lon,lat = NF.((180,45))
        plot_surftemp_timeseries(hspar.nlayers, lon, lat, history_files, joinpath(plotdir,@sprintf("surftemp_lon%d_lat%d.png", lon, lat)))
    end
    # -------------------------------------------------------------
    #
    # ------------------- Branching -----------------------------
    if todo["branch"]
    end
end


#main()
