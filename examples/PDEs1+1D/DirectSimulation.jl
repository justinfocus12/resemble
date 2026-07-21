include("./TruncatedBurgersHopf.jl")

using Statistics: mean, quantile

mutable struct TBHDSScorecard{NFr<:Real} <: AbstractScorecard
    rng::Random.AbstractRNG
    # TODO something about convergence of DS statistics
end

struct TBHDSParams{NFt<:Integer} <: AbstractAlgoParams
    # index of the initial step
    clock_init::Clock{2} 
    clock_spinup::Clock{2}
    Nstep_persnap::NFt 
    Nsnap_perchunk::Ref{NFt} # The number of snapshots that are CREATED when running a chunk of DS. The number of saved-out states will be one greater.  
end
function strrep(dspar::TBHDSParams)
    s = @sprintf("init%d-%d_spinup%d-%d", dspar.clock_init.positions..., dspar.clock_spinup.positions...)
    return s
end

function extend_ensemble!(ens::Ensemble, scores::TBHDSScorecard, dspar::TBHDSParams, tbhpar::TBHParams{NFr}) where NFr<:Real
    Nmem = enssize(ens)
    taproot = s->joinpath(ens.rootdir, "traj", s)
    history_filename = @sprintf("mem%d.jld2", Nmem+1)
    history_filepath = taproot(history_filename)
    pert = zeros(NFr,1)
    sim = TBHSim(tbhpar,deepcopy(dspar.clock_init))
    if Nmem == 0
        Random.rand!(scores.rng, @view(sim.u[2:3]), Float64)
        fdic_newmem = TBHFDIC{NFr}(
                                   addclocks(dspar.clock_init, dspar.clock_spinup), 
                                   dspar.Nstep_persnap, 
                                   dspar.Nsnap_perchunk[], 
                                   nothing, 
                                   pert, 
                                   history_filepath
                                  )
    else
        init_cond_filepath = ens.memlist[Nmem].fdic.history_filepath
        jldopen(init_cond_filepath, "r") do f
            sim.clock.positions .= f["clockpositions"][:,end]
            sim.u .= f["uoft"][:,end]
        end
        fdic_newmem = TBHFDIC{NFr}(
                                   deepcopy(sim.clock), 
                                   dspar.Nstep_persnap, 
                                   dspar.Nsnap_perchunk[], 
                                   init_cond_filepath, 
                                   pert,
                                   history_filepath
                                 )
    end
    synchronize!(sim, tbhpar)
    integrate!(sim, tbhpar; clock_first_snap=fdic_newmem.clock_first_snap, Nsnap=fdic_newmem.Nsnap, Nstep_persnap=fdic_newmem.Nstep_persnap, outfile=fdic_newmem.history_filepath) 
    # Update the databases
    Graphs.add_vertex!(ens.famtree)
    if Nmem > 0; Graphs.add_edge!(ens.famtree, Nmem, Nmem+1); end
    newmem = EnsembleMember{Int64}(0, fdic_newmem.Nsnap, fdic_newmem)
    push!(ens.memlist, newmem) 
    write_ensemble(ens, ens.rootdir)
    write_scorecard(scores, ens.rootdir)
end

function run_direct_simulation()
    todo = Dict{String,Bool}(
                             "overwrite" =>             1,
                             "run" =>                   1,
                             "plot" =>                  1,
                             "compute_extreme_stats" => 0,
                            )

    NFr = Float32
    tbhpar = TBHParams{NFr}(kmax=32)
    clock_init = Clock(tbhpar)
    clock_spinup = Clock(tbhpar)
    clock_spinup.positions .= [12, 0]
    Nstep_persnap = div(tbhpar.dtstep_inv, 20)
    Nsnap_perchunk = Ref(5 * tbhpar.dtstep_inv)
    dspar = TBHDSParams(clock_init, clock_spinup, Nstep_persnap, Nsnap_perchunk)
    rootdir = joinpath(
                       "/Users/justinfinkel/Documents/postdoc_uchicago/resemble_data/PDEs1+1D/TruncatedBurgersHopf/2026-07-20/1",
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
        ens = Ensemble(Int64,rootdir)
        scores = TBHDSScorecard{NFr}(Random.MersenneTwister(7921))
    end

    if todo["run"]
        while enssize(ens) < 5
            extend_ensemble!(ens, scores, dspar, tbhpar)
        end
    end

    if todo["plot"]
        Nmem = enssize(ens)
        uoft,cloft,clockbases = jldopen(ens.memlist[Nmem].fdic.history_filepath, "r") do f
            return f["uoft"],f["clockpositions"],f["clockbases"]
        end
        toft = NFr.(cloft[1,:] .+ cloft[2,:]./tbhpar.dtstep_inv)

        @infiltrate
        plot_hov_trace(uoft, toft, joinpath(plotdir,"hov_trace.png"); x_target=NFr(pi))
    end

    if todo["compute_extreme_stats"]
        # Statistics of interest are the energy over various ranges of x 
        Nmem = enssize(ens)
        durations = [ens.memlist[mem].duration for mem=1:Nmem]
        duration_total = ens.memlist[Nmem].init_time + ens.memlist[Nmem].duration - ens.memlist[1].init_time
        @infiltrate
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

