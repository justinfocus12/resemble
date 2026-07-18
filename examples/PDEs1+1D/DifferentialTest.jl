include("../../src/ModAlgEns.jl")
include("./TruncatedBurgersHopf.jl")

Base.@kwdef struct TBHDFParams{TT<:Integer,NFr<:Real} <: AbstractAlgoParams
    init_time::TT = 0
    duration_spinup::TT
    duration_trunk::TT
    duration_branch::TT
    num_branches::Ref{Integer} # we might want to extend the number of branches 
    pert_wavenum::Integer = 5 # and only modify the phase, not the amplitude 
    dphase_max::NFr = 1.0 # maximum change in a wavenumber as a fraction of the mean magnitude 
end
function strrep(dfpar::TBHDFParams)
    s = @sprintf("t0%d_tr%d_br%d_pwn%d_dpm%.1f", dfpar.init_time, dfpar.duration_trunk, dfpar.duration_branch, dfpar.pert_wavenum, dfpar.dphase_max)
    return s
end

mutable struct TBHDFScorecard{NFr<:Real} <: AbstractScorecard 
    rng::Random.AbstractRNG
    uatxs::Vector{Vector{NFr}} # values of u at x=pi/2 (middle of channel)
    function TBHDFScorecard{NFr}(seed::Integer) where NFr<:Real
        rng = Random.MersenneTwister(seed)
        uatxs = Vector{Vector{NFr}}([])
        return new(rng, uatxs)
    end
end

function extend_ensemble!(ens::Ensemble, scores::TBHDFScorecard, dfpar::TBHDFParams, tbhpar::TBHParams{NFr}) where NFr<:Real
    Nmem = enssize(ens)
    taproot = s->joinpath(ens.rootdir, "traj", s)
    history_filename = @sprintf("mem%d.jld2", Nmem+1)
    history_filepath = taproot(history_filename)
    if Nmem == 0 # spinup 
        sim = TBHSim(tbhpar, scores.rng)
        t_init = -NFr(dfpar.duration_spinup+dfpar.duration_trunk)
        pert = zeros(NFr,1)
        fdic_newmem = TBHFDIC{NFr}(t_init, nothing, pert, history_filepath)
    elseif Nmem == 1 # spun-up, now starting trunk
        t_init = -NFr(dfpar.duration_trunk)
        init_cond_filepath = ens.memlist[1].fdic.history_filepath
        pert = zeros(NFr,1)
        fdic_newmem = TBHFDIC{NFr}(t_init, init_cond_filepath, pert, history_filepath)
        u_init,t_init = jldopen(init_cond_filepath, "r") do f
            f["uoft"][:,end],f["toft"][end]
        end
        sim = TBHSim(tbhpar)
        sim.u .= u_init
    else
        t_init = NFr(0)
        init_cond_filepath = ens.memlist[2].fdic.history_filepath
        pert = [van_der_corput(NFr,dfpar.num_branches[])[Nmem-1]]
        fdic_newmem = TBHFDIC{NFr}(t_init, ens.memlist[2].fdic.history_filepath, pert, history_filepath)
        u_init,t_init = jldopen(init_cond_filepath, "r") do f
            f["uoft"][:,end],f["toft"][end]
        end
        sim = TBHSim(tbhpar)
        sim.u .= u_init
        # Perturb the relevant wavenumber
        sintheta,costheta = sincos(2pi*pert[1])
        uold = sim.u[1+dfpar.pert_wavenum.+[0,tbhpar.kmax]]
        unew = [costheta -sintheta; sintheta costheta]*uold
        sim.u[1+dfpar.pert_wavenum.+[0,tbhpar.kmax]] .= unew
    end
    synchronize!(sim, tbhpar)
    uoft,toft = integrate!(sim, t_init, tbhpar, dfpar.duration_branch; outfile=fdic_newmem.history_filepath) 
    uatx = trajectorize(u->spec2gridpoint(u,NFr(pi)))(uoft)
    push!(scores.uatxs, uatx)
    # Update the databases
    Graphs.add_vertex!(ens.famtree)
    if Nmem > 0; Graphs.add_edge!(ens.famtree, Nmem, Nmem+1); end
    newmem = EnsembleMember{Integer}(round(Integer,t_init/tbhpar.dt), dfpar.duration_branch, fdic_newmem)
    push!(ens.memlist, newmem) 
    write_ensemble(ens, ens.rootdir)
    write_scorecard(scores, ens.rootdir)
end

function run_differential_test()
    todo = Dict{String,Bool}(
                             "overwrite" =>             1,
                             "run" =>                   1,
                             "plot" =>                  1,
                            )

    NFr = Float32
    tbhpar = TBHParams{NFr}(kmax=32)
    init_time = 0
    duration_spinup,duration_trunk,duration_branch = round.(Integer, [10.0, 2.0, 3.0]./tbhpar.dt)
    dfpar = TBHDFParams(; (; init_time, duration_spinup,duration_trunk,duration_branch)..., num_branches=Ref{Integer}(16), pert_wavenum=5, dphase_max=1.0)
    rootdir = joinpath(
                       "/Users/justinfinkel/Documents/postdoc_uchicago/resemble_data/PDEs1+1D/TruncatedBurgersHopf/2026-07-17/1",
                       strrep(tbhpar),
                       strrep(dfpar),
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
        scores = TBHDFScorecard{NFr}(7921)
    end

    if todo["run"]
        while enssize(ens) < dfpar.num_branches[] + 2
            extend_ensemble!(ens, scores, dfpar, tbhpar)
        end
    end

    if todo["plot"]
        Nmem = enssize(ens)
        # Plot uatxs at a certain time vs initial perturbations
    end

end

