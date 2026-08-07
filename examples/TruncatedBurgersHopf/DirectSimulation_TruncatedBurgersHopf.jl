include("./TruncatedBurgersHopf.jl")
import Resemble

struct TBHPhysicsParams{NFr<:Real} <: Resemble.AbstractPhysicsParams{NFr}
    # Just a container 
    tbhpm::TBHParams
end

Base.@kwdef struct TBHDirectSimulationFDIC{NFr<:Real} <: Resemble.AbstractMemberFDIC 
    # forcing, duration
    Nsnap::Int64
    dtsnap::Rational{Int64}
    # initial conditions 
    t_init::Rational{Int64}
    init_cond_filepath::Union{Nothing,String} # this might be perturbed before running the simulation
    traj_filepath::String # trajectory (maybe reduced version) 
    term_cond_filepath::String # Restart file 
end


function Resemble.integrate_and_observe(phpm::TBHPhysicsParams{NFr}, fdic::TBHDirectSimulationFDIC{NFr}) where NFr<:Real
    tbhpm = phpm.tbhpm
    u_init = jldopen(fdic.init_cond_filepath,"r") do f
        return f["u"]
    end
    tsnaps = fdic.t_init .+ fdic.dtsnap.*collect(0:(fdic.Nsnap-1))
    Nstep_persnap = ceil(Int64, fdic.dtsnap/tbhpm.dtstep_default)
    usnaps = zeros(NFr, (2*tbhpm.kmax+1,fdic.Nsnap))
    Rsnaps,sim = integrate_and_observe!(usnaps, intensity_fun, u_init, NFr(fdic.t_init), NFr(tbhpm.dtstep_default), Nstep_persnap, 0, tbhpm)
    #@infiltrate
    #error()
    # ---------- save the simulation --------------
    mkpath(dirname(fdic.traj_filepath))
    jldopen(fdic.traj_filepath, "w") do f
        f["usnaps"] = usnaps
        f["tsnaps"] = tsnaps
    end
    # ---------- save the end state --------------
    mkpath(dirname(fdic.term_cond_filepath))
    jldopen(fdic.term_cond_filepath, "w") do f
        f["u"] = sim.u
        f["t"] = tsnaps[fdic.Nsnap]
    end
    return Rsnaps  
end

"""
Calculate the observable of interest for extremes. Should be a function only of the current snapshot. Call it R ("rainfall"). 
"""
function Resemble.intensity_fun(u::Vector{NFr}) where {NFr<:Real}
    return spec2gridpoint(u,NFr(pi))^2/2
end

function snaps_of_member(memb::Resemble.EnsembleMember)
    fdic = memb.fdic
    ssnaps = memb.sime_init .+ collect(0:(fdic.Nsnap-1))
    tsnaps = fdic.t_init .+ fdic.dtsnap.*collect(0:(fdic.Nsnap-1))
    return ssnaps,tsnaps
end

function Resemble.build_fdic_from_parent(fdic_anc::TBHDirectSimulationFDIC{NFr}, Nsnap::Int64, Nmemb::Int64, alpm::Resemble.DirectSimulationParams{NFr}, phpm::TBHPhysicsParams{NFr}, trajdir::String) where NFr<:Real
    trajdir_memb = joinpath(trajdir,"memb$(Nmemb+1)")
    args = (;
            Nsnap=alpm.Nsnap_chunk[],
            dtsnap=fdic_anc.dtsnap,
            t_init=fdic_anc.t_init + (fdic_anc.Nsnap-1)*fdic_anc.dtsnap,
            init_cond_filepath=fdic_anc.term_cond_filepath,
            traj_filepath=joinpath(trajdir_memb, "traj.jld2"),
            term_cond_filepath=joinpath(trajdir_memb, "term_cond.jld2")
           )
    return TBHDirectSimulationFDIC{NFr}(; args...)
end

function run_DirectSimulation_TBH()
    todo = Dict{String,Bool}(
                             "overwrite" =>                     0,
                             "run" =>                           0,
                             # Summary plots of dynamics and statistics 
                             # Generic plots that apply to any system
                             "plot_spaghettus" =>               0,
                             "plot_return_curves" =>            0,
                             # Specific plots that apply to the TruncatedBurgersHopf system
                             "plot_hovmoller" =>                1,
                             "plot_spectrum" =>                 0,
                            )

    computer = "jflaptop"
    NFr = Float32
    phpm = TBHPhysicsParams{NFr}(TBHParams{NFr}(kmax=32))
    dtsnap = 1//60
    # ---- bespoke parameters ------
    duration_spinup = Rational{Int64}(100)
    args = (;
            sime_root=0,
            Nsnap_chunk=Ref{Int64}(100/dtsnap+1),
            Nchunk=Ref{Int64}(12),
           )
    alpm = Resemble.DirectSimulationParams{NFr}(; args...)
    exptdir = let
        if computer == "jflaptop"
            "/Users/justinfinkel/Documents/postdoc_uchicago/resemble_data/PDEs1+1D/TruncatedBurgersHopf/2026-08-07/1"
        elseif computer == "dsicluster"
            "/net/scratch/jfinkel/resemble/PDEs1+1D/TruncatedBurgersHopf/2026-07-21/2"
        end
    end
    # ------------------------------
    rootdir = joinpath(exptdir, slug(phpm.tbhpm), Resemble.slug(alpm))
    mkpath(rootdir)
    trajdir = joinpath(rootdir, "traj")
    mkpath(trajdir)
    plotdir = joinpath(rootdir, "plot")
    mkpath(plotdir)
    if (!todo["overwrite"]) && isfile(joinpath(rootdir, "ensemble.jld2")) && isfile(joinpath(rootdir,"scorecard.jld2"))
        ense,scrd = Resemble.load_algo_state(rootdir)
    else
        # Here, seed or handcraft an initial condition.  
        init_cond_filepath = joinpath(trajdir,"preroot.jld2")
        rng = Random.MersenneTwister(4766)
        u_init = zeros(NFr, 2*phpm.tbhpm.kmax+1)
        Random.rand!(rng, @view(u_init[2:3]))
        Nstep_spinup = round(Int64, duration_spinup/phpm.tbhpm.dtstep_default)
        t_spinup_init = -duration_spinup
        t_spinup_term = t_spinup_init + Nstep_spinup*phpm.tbhpm.dtstep_default
        sim_spinup,usnaps_spinup = integrate(u_init, NFr(t_spinup_init), NFr(phpm.tbhpm.dtstep_default), Nstep_spinup, Int64(dtsnap/phpm.tbhpm.dtstep_default), 0, phpm.tbhpm)
        jldopen(init_cond_filepath,"w") do f
            f["u"] = sim_spinup.u
            f["t"] = t_spinup_term
        end
        args = (;
                Nsnap=alpm.Nsnap_chunk[], 
                dtsnap=dtsnap, 
                t_init=t_spinup_term,
                init_cond_filepath=init_cond_filepath, 
                traj_filepath=joinpath(trajdir,"memb1","traj.jld2"),
                term_cond_filepath=joinpath(trajdir,"memb1","term_cond.jld2")
               )
        fdic_root = TBHDirectSimulationFDIC{NFr}(; args...)
        ense,scrd = Resemble.initialize_ensemble(fdic_root, alpm, phpm)
        Resemble.save_algo_state(ense, scrd, rootdir)
    end

    if todo["run"]
        while Resemble.enssize(ense) < Resemble.fullsize(alpm)
            println("Ensemble is $(Resemble.enssize(ense))/$(Resemble.fullsize(alpm)) grown")
            Resemble.extend_ensemble!(ense, scrd, alpm, phpm, trajdir)
            Resemble.save_algo_state(ense, scrd, rootdir)
        end
    end

    if todo["plot_hovmoller"]
        Nmemb = Resemble.enssize(ense)
        # ---------------------- Hovmollers -----------------------
        membs_to_hov = Vector{Int64}([1])
        for memb = membs_to_hov
            plot_hovmoller(ense.memlist[memb].fdic.traj_filepath, joinpath(plotdir, "hov_memb$(memb).png"))
        end

        # ------------------------------------------------------
        
    end
    # DS-based extreme value analysis workflow: plot spaghetti, estimate GEV and GPD, do sensitivity analysis. Once for each observable. Then this informs what to do with EB. 
    if todo["plot_spaghettus"]
        ense,scrd = Resemble.load_algo_state(rootdir)
        t_init = ense.memlist[1].fdic.t_init
        spaghettus_kwargs = (; t_init, dtsnap, plotdir, tmax_plot=t_init+50)
        Resemble.plot_spaghettus(ense, scrd, alpm; spaghettus_kwargs..., Rlabel="(½)𝑢(π,𝑡)²")
        # Plot other observable functions 
        obsfunmaker(G::Function) = fdic->jldopen(fdic.traj_filepath,"r") do f; return G(f["usnaps"]); end
        # stretched exponential 
        pow = 1
        Resemble.plot_spaghettus(ense, scrd, alpm; 
                        spaghettus_kwargs..., 
                        load_observable_fun=obsfunmaker(trajectorize(Us->exp(pow*spec2gridpoint(Us,NFr(pi))))),
                        Rlabel=@sprintf("exp[%d𝑢(π,𝑡)]",pow), figfile_suffix=@sprintf("_exp%du",pow),
                        obsscale=log10,
                       )
        # velocity not squared
        Resemble.plot_spaghettus(ense, scrd, alpm; 
                        spaghettus_kwargs..., 
                        load_observable_fun=obsfunmaker(Us->spec2gridpoint(Us,NFr(pi))), 
                        Rlabel="𝑢(π,𝑡)", figfile_suffix="_u"
                       )
        # global energy
        Resemble.plot_spaghettus(ense, scrd, alpm; 
                        spaghettus_kwargs..., 
                        load_observable_fun=obsfunmaker(energy),
                        Rlabel="𝐸(𝑡)", figfile_suffix="_E"
                       )
        # global velocity cubed
        Resemble.plot_spaghettus(ense, scrd, alpm; 
                        spaghettus_kwargs..., 
                        load_observable_fun=obsfunmaker(trajectorize(meancube)),
                        Rlabel="⟨𝑢³⟩(𝑡)", figfile_suffix="_u3"
                       )
    end
    if todo["plot_return_curves"]
        ense,scrd = Resemble.load_algo_state(rootdir)
        # Show return period curves estimated by both block maxima and peaks-over-threshold, using a range of block sizes and thresholds respectively. 
        block_lengths = Int64.([5,20]./dtsnap)
        threshold_ccdf_levels = NFr.(1 ./ 10 .^ [1,2,3,4,5])
        Resemble.plot_return_curves(ense, scrd, alpm; plotdir, dtsnap, block_lengths, threshold_ccdf_levels)
    end
end



