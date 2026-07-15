include("../../src/ModAlgEns.jl")
include("./TruncatedBurgersHopf.jl")

mutable struct TBHDSScorecard{NFr<:Real} <: AbstractScorecard
    rng::Random.AbstractRNG
    # TODO something about convergence of DS statistics
end

function extend_ensemble!(ens::AbstractEnsemble, scores::TBHDSScorecard, dspar::DSParams, tbhpar::TBHParams{Nfr}) where NFr<:Real
    Nmem = enssize(ens)
    taproot = s->joinpath(ens.rootdir, s)
    if Nmem == 0
        sim = TBHSim(tbhpar, scores.rng)
        t_init = 0.0
        fdic_newmem = TBHFDIC{NFr}(nothing, zeros(NF,1), )
    else
        init_cond_filepath = taproot(ens.memlist[Nmem].fdic["history_filename"])
        history_filename = @sprintf("mem%d.jld2", Nmem+1)
        fdic_newmem = TBHFDIC{NFr}(init_cond_filepath, output_dirpath, pert, history_filename)
        u_init,t_init = jldopen() do f
            f["uoft"][:,end],f["toft"][end]
        end
        sim = TBHSim(par)
        sim.u .= u_init
    end
    synchronize!(sim)
    integrate!(sim, t_init, tbhpar, dspar.chunk_duration[]; outfile=fdic_newmem["history_filepath"]) 
    # Update the databases
    Graphs.add_vertex!(ens.famtree)
    if Nmem > 0; Graphs.add_edge!(ens.famtree, Nmem, Nmem+1); end
    newmem = EnsembleMember{Integer}(t_init, dspar.chunk_duration[], fdic_newmem)
    push!(ens.memlist, newmem) 
    write_ensemble(ens, ens.rootdir)
    write_scorecard(scores, ens.rootdir)
end

function run_direct_simulation()
    todo = Dict{String,Bool}(
                             "run" =>           1,
                             "plot" =>          1,
                            )

    exptdir = "/Users/justinfinkel/Documents/postdoc_uchicago/resemble_data/PDEs1+1D/2026-07-15/TruncatedBurgersHopf/1"
    tbhpar = TBHParams()
    dspar = DSParams(0)
    # TODO make format strings to label experimental folders
    rootdir = joinpath(exptdir, "traj")
    plotdir = joinpath(rootdir, "plot")
    mkpath(exptdir)
    mkpath(rootdir)
    mkpath(plotdir)

    if todo["run"]
        ens = Ensemble(Integer,rootdir)
        scores = TBHDSScorecard(Random.MersenneTwister(7921))

