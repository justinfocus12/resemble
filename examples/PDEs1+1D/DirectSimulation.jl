include("../../src/ModAlgEns.jl")
include("./TruncatedBurgersHopf.jl")

using Statistics: mean, quantile

mutable struct TBHDSScorecard{NFr<:Real} <: AbstractScorecard
    rng::Random.AbstractRNG
    # TODO something about convergence of DS statistics
end

function extend_ensemble!(ens::Ensemble, scores::TBHDSScorecard, dspar::DSParams, tbhpar::TBHParams{NFr}) where NFr<:Real
    Nmem = enssize(ens)
    taproot = s->joinpath(ens.rootdir, "traj", s)
    history_filename = @sprintf("mem%d.jld2", Nmem+1)
    history_filepath = taproot(history_filename)
    pert = zeros(NFr,1)
    if Nmem == 0
        sim = TBHSim(tbhpar)
        sim.u[2:3] .= 0.5
        synchronize!(sim, par)
        t_init = NFr(0)
        fdic_newmem = TBHFDIC{NFr}(t_init, nothing, pert, history_filepath)
    else
        init_cond_filepath = ens.memlist[Nmem].fdic.history_filepath
        u_init,t_init = jldopen(init_cond_filepath, "r") do f
            f["uoft"][:,end],f["toft"][end]
        end
        fdic_newmem = TBHFDIC{NFr}(t_init, init_cond_filepath, pert, history_filepath)
        sim = TBHSim(tbhpar)
        sim.u .= u_init
    end
    synchronize!(sim, tbhpar)
    integrate!(sim, t_init, tbhpar, dspar.chunk_duration[]; outfile=fdic_newmem.history_filepath) 
    # Update the databases
    Graphs.add_vertex!(ens.famtree)
    if Nmem > 0; Graphs.add_edge!(ens.famtree, Nmem, Nmem+1); end
    newmem = EnsembleMember{Integer}(round(Integer,t_init/tbhpar.dt), dspar.chunk_duration[], fdic_newmem)
    push!(ens.memlist, newmem) 
    write_ensemble(ens, ens.rootdir)
    write_scorecard(scores, ens.rootdir)
end

function run_direct_simulation()
    todo = Dict{String,Bool}(
                             "overwrite" =>             1,
                             "run" =>                   1,
                             "plot" =>                  1,
                             "compute_extreme_stats" => 1,
                            )

    NFr = Float32
    tbhpar = TBHParams{NFr}(kmax=32)
    chunk_duration = round(Integer, 10.0/tbhpar.dt)
    dspar = DSParams(0, Ref(chunk_duration))
    rootdir = joinpath(
                       "/Users/justinfinkel/Documents/postdoc_uchicago/resemble_data/PDEs1+1D/TruncatedBurgersHopf/2026-07-17/1",
                       strrep(tbhpar),
                       strrep(dspar),
                      )
    mkpath(rootdir)
    trajdir = joinpath(rootdir, "traj")
    mkpath(trajdir)
    plotdir = joinpath(rootdir, "plot")
    mkpath(plotdir)
    if (!todo["overwrite"]) && isfile(joinpath(rootdir, "ensemble.jld2")) && isfile(joinpath(rootdir,"scorecard.jld2"))
        ens,scores = read_ensemble_scores(rootdir)
    else
        ens = Ensemble(Integer,rootdir)
        scores = TBHDSScorecard{NFr}(Random.MersenneTwister(7921))
    end

    if todo["run"]
        while enssize(ens) < 5
            extend_ensemble!(ens, scores, dspar, tbhpar)
        end
    end

    if todo["plot"]
        Nmem = enssize(ens)
        uoft,toft = jldopen(ens.memlist[Nmem].fdic.history_filepath, "r") do f
            return f["uoft"],f["toft"]
        end
        plot_hov_trace(uoft, toft, joinpath(plotdir,"hov_trace.png"); obsfun=energy, x_target=NFr(pi))
    end

    if todo["compute_extreme_stats"]
        # Statistics of interest are the energy over various ranges of x 
        Nmem = enssize(ens)
        durations = [ens.memlist[mem].duration for mem=1:Nmem]
        duration_total = ens.memlist[Nmem].init_time + ens.memlist[Nmem].duration - ens.memlist[1].init_time
        @assert sum(durations) == duration_total
        obsfun = trajectorize(u->exp(spec2gridpoint(u, NFr(pi))/2))
        obsname = "exp[𝑢(π,𝑡)/2]"
        Roft = zeros(NFr,duration_total+1)
        toft = zeros(NFr,duration_total+1)
        it1 = 1
        for mem = 1:Nmem
            jldopen(ens.memlist[mem].fdic.history_filepath, "r") do f
                Roft_new = obsfun(f["uoft"])
                if mem > 1
                    @assert toft[it1] .== f["toft"][1]
                    @assert Roft[it1] == Roft_new[1]
                end
                Roft[it1:it1+durations[mem]] .= Roft_new
                toft[it1:it1+durations[mem]] .= f["toft"]
                it1 += durations[mem]
            end
        end

        duration_spinup = round(Integer, 5/tbhpar.dt)
        duration_plot = round(Integer, 2.5/tbhpar.dt)
        duration_stat = duration_total - duration_spinup

        tidx_plot = duration_spinup+1 .+ (1:duration_plot)
        tidx_stat = duration_spinup+1 .+ (1:duration_stat)

        Rmin,Rmax = [1.01 -0.01; -0.01 1.01] * collect(extrema(Roft))
        bineds = range(Rmin, Rmax; length=40)
        Rccdf = mean(Roft[tidx_stat] .> bineds'; dims=1)[1,:]
        Rpdf = -diff(Rccdf)./diff(bineds)
        binmids = (bineds[1:end-1].+bineds[2:end])./2


        fig = Figure(size=(500,200))
        lout = fig[1,1] = GridLayout()
        ax1 = Axis(lout[1,1]; theme_ax()..., xlabel="𝑡", ylabel=obsname, limits=(tuple(toft[tidx_plot[[1,end]]]...), (Rmin,Rmax)))
        lines!(ax1, toft[tidx_plot], Roft[tidx_plot]; color=:black)
        ax2 = Axis(lout[1,2]; theme_ax()..., title="PDF", limits=((minimum(filter(>(0), Rpdf)), maximum(Rpdf)), (Rmin,Rmax)), ylabelvisible=false, yticklabelsvisible=false, xscale=log10)
        scatterlines!(ax2, Rpdf, binmids; color=:black)

        linkyaxes!(ax1,ax2)
        colgap!(lout, 1, 0)
        colsize!(lout, 1, Relative(4/5))

        save(joinpath(plotdir,"timeseries_pdf.png"), fig)
        
    end
end

