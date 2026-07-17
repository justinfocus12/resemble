include("../../src/ModAlgEns.jl")
include("./TruncatedBurgersHopf.jl")

Base.@kwdef struct TBHDFParams{TT<:Integer,NFr<:Real} <: AbstractAlgoParams
    init_time::TT = 0
    duration_spinup::TT
    duration_trunk::TT
    duration_branch::TT
    num_branches::Ref{Integer} # we might want to extend the number of branches 
    pert_wavenum::Integer = 5 # and only modify the phase, not the amplitude 
    dphase_max::NF = 1.0 # maximum change in a wavenumber as a fraction of the mean magnitude 
end
function strrep(dfpar::TBHDFParams)
    s = @sprintf("t0%d_tr%d_br%d_pwn%d_dpm", init_time, duration_trunk, duration_branch, pert_wavenum, dphase_max)
    return s
end

mutable struct TBHDFScorecard{NFr<:Real} <: AbstractScorecard 
    rng::Random.AbstractRNG
    edens_peaks::Vector{NFr} # energy density of the spin-on
    edens_peak_timings::Vector{Integer} # the trajectory timestep where the max occurs. It can be zero, which signifies the branch point from its ancestor. 
    function TBHDFScorecard{NFr}(seed::Integer)
        rng = Random.MersenneTwister(seed)
        edens_peaks = zeros(NFr, 0)
        edens_peak_timings = zeros(Integer, 0)
        return new(rng, edens_peaks, edens_peak_timings)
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
        pert = zeros(NFr,1)
        fdic_newmem = TBHFDIC{NFr}(t_init, ens.memlist[1].fdic.history_filepath, pert, history_filepath)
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
    uoft,toft = integrate!(sim, t_init, tbhpar, dspar.chunk_duration[]; outfile=fdic_newmem.history_filepath) 
    eatx = trajectorize(u->spec2gridpoint(u,NFr(pi)))(uoft).^2/2
    eatxmaxval,eatxmaxtim = findmax(eatx)
    # TODO be more systematic about the quantity of interest
    push!(scores.edens_peaks, eatxmaxval)
    push!(scores.edens_peak_timings, eatxmaxtim)
    # Update the databases
    Graphs.add_vertex!(ens.famtree)
    if Nmem > 0; Graphs.add_edge!(ens.famtree, Nmem, Nmem+1); end
    newmem = EnsembleMember{Integer}(round(Integer,t_init/tbhpar.dt), dspar.chunk_duration[], fdic_newmem)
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
    duration_spinup,duration_trunk,duration_branch = round.(Integer, [10.0, 2.0, 3.0]./dt)
    dfpar = DFParams((; init_time, duration_spnup,duration_trunk,duration_branch)..., num_branche=Ref{Integer}(16), pert_wavenum=5, dphase_max=1.0)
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
        # TODO figure out how the scorecard works 
        scores = TBHDFScorecard{NFr}(Random.MersenneTwister(7921))
    end

    if todo["run"]
        while enssize(ens) < dfpar.num_branches[] + 2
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
        @assert sum(durations) == duration(total)
        obsfun = trajectorize(u->spec2gridpoint(u, 1.0*pi))
        Roft = zeros(duration_total+1)
        toft = zeros(duration_total+1)
        it1 = 1
        for mem = 1:Nmem
            jldopen(ens.memlist[Nmem].fdic.history_filepath, "r") do f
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
        duration_plot = round(Integer, 1.25/tbhpar.dt)
        duration_stat = duration_total - duration_spinup

        tidx_plot = duration_spinup+1 .+ (1:duration_plot)
        tidx_stat = duration_spinup+1 .+ (1:duration_stat)

        bineds = range(0, maximum(Roft)*1.01; length=40)
        Rccdf = mean(Roft[tidx_stat] .> bineds'; dims=1)[1,:]
        Rpdf = -diff(Rccdf)./diff(bineds)
        binmids = (bineds[1:end-1].+bineds[2:end])./2


        fig = Figure(size=(500,200))
        lout = fig[1,1] = GridLayout()
        ax1 = Axis(lout[1,1]; theme_ax()..., xlabel="𝑡", ylabel="𝑢(π,𝑡)")
        lines!(ax1, toft[tidx_plot], Roft[tidx_plot]; color=:black)
        ax2 = Axis(lout[1,2]; theme_ax()..., xlabel="𝑝(𝑅)")
        scatterlines!(ax2, Rpdf, binmids; color=:black)
        save(joinpath(plotdir,"timeseries_pdf.png"), fig)
        
    end
end

