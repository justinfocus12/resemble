include("../../src/ModAlgEns.jl")
include("./TruncatedBurgersHopf.jl")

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
        sim = TBHSim(tbhpar, scores.rng)
        t_init = NFr(0)
        fdic_newmem = TBHFDIC{NFr}(nothing, pert, history_filepath)
    else
        init_cond_filepath = ens.memlist[Nmem].fdic.history_filepath
        fdic_newmem = TBHFDIC{NFr}(init_cond_filepath, pert, history_filepath)
        u_init,t_init = jldopen(init_cond_filepath, "r") do f
            f["uoft"][:,end],f["toft"][end]
        end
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
                             "overwrite" =>     0,
                             "run" =>           0,
                             "plot" =>          1,
                            )

    NFr = Float32
    tbhpar = TBHParams{NFr}(kmax=32)
    chunk_duration = round(Integer, 10.0/tbhpar.dt)
    dspar = DSParams(0, Ref(chunk_duration))
    rootdir = joinpath(
                       "/Users/justinfinkel/Documents/postdoc_uchicago/resemble_data/PDEs1+1D/TruncatedBurgersHopf/2026-07-15/1",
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
        plot_hov_trace(uoft, toft, energy, joinpath(plotdir,"hov_trace.png"))
    end
end

