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

#using .ModAlgEns

# Essentially we're running two of what will become "Ensemble" instances here

# --------- For the RestartTest algorithm --------
struct HeldSuarezRestartTestParams{TT<:Integer} <: AbstractAlgoParams
    init_time::TT
    chunk_durations::NTuple{2,TT} 
end


mutable struct HeldSuarezRSTScorecard <: AbstractScorecard
    # some notion of statistical convergence for the long simulation, or the number of blocks, or something that dictates how much it should be extended
    Nmem::Unsigned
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
    dt_at_T31_seconds::Integer = 300
    # time origin with respect to which the DSParams init_time is measured 
    origin_year::Integer = 2012
    origin_month::Integer = 12
    origin_day::Integer = 21
end
function NFof(hspar::HeldSuarezParams{NF}) where NF; return NF; end
function time_origin(hspar::HeldSuarezParams)
    return DateTime(hspar.origin_year, hspar.origin_month, hspar.origin_day)
end
function held_suarez_model_setup(hspar::HeldSuarezParams{NF}, start_with_euler::Bool) where NF<:Real
    spectral_grid = SpectralGrid(trunc=hspar.trunc, nlayers=hspar.nlayers, Grid=FullGaussianGrid, dealiasing=3)
    spectrans = SpectralTransform(spectral_grid)
    planet = Earth(NF; daily_cycle=false, axial_tilt=0, seasonal_cycle=false, )
    orography = NoOrography(spectral_grid)
    time_stepping = Leapfrog(spectral_grid; Δt_at_T31=Second(hspar.dt_at_T31_seconds), robert_filter=NF(0), williams_filter=NF(0), start_with_euler=start_with_euler)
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
    return (; spectral_grid, spectrans, planet, orography, time_stepping, model_const_kwargs)
end

function slice_timeseries(NF::Type{<:Real}, historyfiles::Vector{String}, vblname::String, dimsel::Dict{String,<:Number}; use_vsel::Bool=true)
    (Vsegs,) = ntuple(_->Vector{Vector{NF}}([]), 1)
    tsegs = Vector{Vector{DateTime}}([])
    for (i,dsfile) in enumerate(historyfiles)
        newslice,newtime = NC.NCDataset(dsfile,"r") do ds
            newslice = (use_vsel ? vsel : isel)(ds, vblname, dimsel; dimsout=["time"], dropdims=true)
            newtime = Array(ds["time"])
            return (newslice,newtime)
        end
        if i>1
            @show tsegs[i-1][end], newtime[1]
            @assert (tsegs[i-1][end]==newtime[1])
            if false && !(Vsegs[i-1][end]==newslice[1]) 
                @infiltrate
                error()
            end
        end
        push!(Vsegs, newslice[2:end])
        push!(tsegs, newtime[2:end])
    end
    Vconcat = reduce(vcat, Vsegs)
    tconcat = reduce(vcat, tsegs)
    return Vconcat, tconcat
end

function vsel(
        ds::NC.NCDataset, 
        vblname::String, 
        dimsel::Dict{String,NF},
        ; 
        dimsout::Union{Nothing,Vector{String}}=nothing,
        dropdims::Bool=false,
    ) where NF<:Real
    dimisel = Dict{String,Integer}()
    for (key,val) in dimsel
        dimisel[key] = argmin(abs.(ds[key] .- dimsel[key]))
    end
    return isel(ds, vblname, dimisel; dimsout=dimsout, dropdims=dropdims)
end


function isel(
        ds::NC.NCDataset, 
        vblname::String, 
        dimisel::Dict{String,<:Integer},
        ; 
        dimsout::Union{Nothing,Vector{String}}=nothing,
        dropdims::Bool=false,
    )
    dimsin = NC.dimnames(ds[vblname])
    @assert isnothing(dimsout) || length(dimsout)==length(dimsin)-length(dimisel)*dropdims
    idx = Vector{Union{Int64,UnitRange{Int64}}}([1:ds.dim[dimname] for dimname=dimsin])
    for (dimname,dimval) in dimisel
        i_dim = findfirst(==(dimname), dimsin)
        idx[i_dim] = dropdims ? dimval : dimval:dimval
    end
    dssliced = ds[vblname][idx...]
    dimssliced = dropdims ? setdiff(dimsin, keys(dimisel)) : dimsin 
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
        surftemp = isel(ds, "temp", Dict("layer"=>i_layer,"time"=>1); dimsout=["lon","lat"], dropdims=true)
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

function plot_surftemp_timeseries(nlayers::Integer, lat::NF, lon::NF, historyfiles::Vector{String}, imgfile::String; ax_kwargs::Ornt{NamedTuple}=nothing, hm_kwargs::Ornt{NamedTuple}=nothing) where NF<:Real
    if isnothing(ax_kwargs); ax_kwargs = (;); end
    if isnothing(hm_kwargs); hm_kwargs = (;); end
    temphist,thist = slice_timeseries(NF, historyfiles, "temp", Dict{String,NF}("layer"=>nlayers, "lon"=>180, "lat"=>45); use_vsel=true)
    plot_timeseries_ccdf(temphist, thist, imgfile; tspan_plot=(thist[end]-Day(30), thist[end]))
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
    if Nmem>=1; Graphs.add_edge!(ens.famtree, Nmem, Nmem+1); end
    scores.Nmem += 1

    write_ensemble(ens, ens.rootdir)
    write_scorecard(scores, ens.rootdir)
end


function extend_ensemble!(ens::Ensemble, scores::HeldSuarezRSTScorecard, rstpar::HeldSuarezRestartTestParams{TT}, hspar::HeldSuarezParams{NF}) where {TT<:Integer,NF<:Real}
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
                              NF(0), 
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
        @infiltrate
        run!(sim; period=model.output.interval*rstpar.chunk_durations[1], output=false)
        @infiltrate
        #sim.model.time_stepping.start_with_euler = false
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

function test_restart()
    # Run two independent simulations of same initial conditions and same length, but splitting it into two chunks in the second simulation. Do they match? 
    # First question for design: should I make a whole new algorithm for this, or just put together two DS's? Maybe there should be a compositionality between Algorithms. 
    todo = Dict{String,Bool}(
                             "RST_run" =>       1,
                             "RST_plot" =>      1,
                            )
    NF = Float32
    TT = Int64

    rootdir = joinpath("/net/scratch/jfinkel/resemble/primitivedry","2026-07-11","1","RestartTest")
    overwrite = true
    mkpath(rootdir)
    plotdir = joinpath(rootdir,"plot")
    mkpath(plotdir)

    hspar = HeldSuarezParams{NF}()
    if isfile(joinpath(rootdir, "ensemble.jld2")) && (!overwrite)
        ens,scores = read_ensemble_scores(rootdir)
    else
        ens = Ensemble(TT, rootdir)
        scores = HeldSuarezDSScorecard(Int64(0))
    end
    rstpar = HeldSuarezRestartTestParams{TT}(2*4, (1*4,2*4)) # start 2 days after the time origin, and run each chunk for 20 days 
    scores = HeldSuarezRSTScorecard(Int64(0))
    if todo["RST_run"]
        while enssize(ens) < 4
            extend_ensemble!(ens, scores, rstpar, hspar)
        end
    end
    if todo["RST_plot"]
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
