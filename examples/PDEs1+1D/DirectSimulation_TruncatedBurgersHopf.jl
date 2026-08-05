include("./TruncatedBurgersHopf.jl")
include("../../src/DirectSimulation.jl")


Base.@kwdef struct TBHDirectSimulationFDIC{NFr<:Real} <: AbstractMemberFDIC 
    # forcing, duration
    Nsnap::Int64
    dtsnap::Rational{Int64}
    # initial conditions 
    t_init::Rational{Int64}
    init_cond_filepath::Union{Nothing,String} # this might be perturbed before running the simulation
    traj_filepath::String # trajectory (maybe reduced version) 
    term_cond_filepath::String # Restart file 
end


function integrate_and_observe(phpm::TBHParams{NFr}, fdic::TBHDirectSimulationFDIC{NFr}) where NFr<:Real
    u_init = jldopen(fdic.init_cond_filepath,"r") do f
        return f["u"]
    end
    tsnaps = fdic.t_init .+ fdic.dtsnap.*collect(0:(fdic.Nsnap-1))
    Nstep_persnap = ceil(Int64, fdic.dtsnap/phpm.dtstep_default)
    usnaps = zeros(NFr, (2*phpm.kmax+1,fdic.Nsnap))
    Rsnaps,sim = integrate_and_observe!(usnaps, intensity_fun, u_init, NFr(fdic.t_init), NFr(phpm.dtstep_default), Nstep_persnap, 0, phpm)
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
function intensity_fun(u::Vector{NFr}) where {NFr<:Real}
    return spec2gridpoint(u,NFr(pi))^2/2
end

function severity_from_intensity(R::Vector{NFr}) where NFr<:Real
    return maximum(R)
end

function snaps_of_member(memb::EnsembleMember)
    fdic = memb.fdic
    ssnaps = memb.sime_init .+ collect(0:(fdic.Nsnap-1))
    tsnaps = fdic.t_init .+ fdic.dtsnap.*collect(0:(fdic.Nsnap-1))
    return ssnaps,tsnaps
end

function build_fdic_from_parent(fdic_anc::TBHDirectSimulationFDIC{NFr}, Nsnap::Int64, Nmemb::Int64, alpm::DirectSimulationParams{NFr}, phpm::TBHParams{NFr}, trajdir::String) where NFr<:Real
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
                             "plot_hovmoller" =>                0,
                             "plot_spaghettus" =>               0,
                             "plot_return_curves" =>            1,
                            )

    computer = "jflaptop"
    NFr = Float32
    phpm = TBHParams{NFr}(kmax=32)
    dtsnap = 1//60
    # ---- bespoke parameters ------
    born_rule = first
    pert_wavenum = 4
    duration_spinup = Rational{Int64}(100)
    args = (;
            sime_root=0,
            Nsnap_chunk=Ref{Int64}(100/dtsnap+1),
            Nchunk=Ref{Int64}(3),
           )
    alpm = DirectSimulationParams{NFr}(; args...)
    exptdir = let
        if computer == "jflaptop"
            "/Users/justinfinkel/Documents/postdoc_uchicago/resemble_data/PDEs1+1D/TruncatedBurgersHopf/2026-08-04/2"
        elseif computer == "dsicluster"
            "/net/scratch/jfinkel/resemble/PDEs1+1D/TruncatedBurgersHopf/2026-07-21/2"
        end
    end
    # ------------------------------
    rootdir = joinpath(exptdir, slug(phpm), slug(alpm), @sprintf("pwn%d", pert_wavenum))
    mkpath(rootdir)
    trajdir = joinpath(rootdir, "traj")
    mkpath(trajdir)
    plotdir = joinpath(rootdir, "plot")
    mkpath(plotdir)
    if (!todo["overwrite"]) && isfile(joinpath(rootdir, "ensemble.jld2")) && isfile(joinpath(rootdir,"scorecard.jld2"))
        ense,scrd = load_algo_state(rootdir)
    else
        # Here, seed or handcraft an initial condition.  
        init_cond_filepath = joinpath(trajdir,"preroot.jld2")
        rng = Random.MersenneTwister(4766)
        u_init = zeros(NFr, 2*phpm.kmax+1)
        Random.rand!(rng, @view(u_init[2:3]))
        Nstep_spinup = round(Int64, duration_spinup/phpm.dtstep_default)
        t_spinup_init = -duration_spinup
        t_spinup_term = t_spinup_init + Nstep_spinup*phpm.dtstep_default
        sim_spinup,usnaps_spinup = integrate(u_init, NFr(t_spinup_init), NFr(phpm.dtstep_default), Nstep_spinup, Int64(dtsnap/phpm.dtstep_default), 0, phpm)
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
        ense,scrd = initialize_ensemble(fdic_root, alpm, phpm)
        save_algo_state(ense, scrd, rootdir)
    end

    if todo["run"]
        while enssize(ense) < fullsize(alpm)
            println("Ensemble is $(enssize(ense))/$(fullsize(alpm)) grown")
            extend_ensemble!(ense, scrd, alpm, phpm, trajdir)
            save_algo_state(ense, scrd, rootdir)
        end
    end

    if todo["plot_hovmoller"]
        Nmemb = enssize(ense)
        # ---------------------- Hovmollers -----------------------
        membs_to_hov = Vector{Int64}([])
        for memb = membs_to_hov
            plot_hov_trace(ense.memlist[memb].fdic.traj_filepath, joinpath(plotdir, "hov_memb$(memb).png"); obsfun=intensity_fun, obsfunlabel="(½)𝑢(π,𝑡)²", obsfunlims=(0,maximum(scrd.Ss)))
        end

        # ------------------------------------------------------
        
    end
    if todo["plot_spaghettus"]
        ense,scrd = load_algo_state(rootdir)
        t_init = ense.memlist[1].fdic.t_init
        plot_spaghettus(ense, scrd, alpm; plotdir, t_init, dtsnap, tmin_plot=t_init, tmax_plot=t_init+50, Rlabel="(½)𝑢(π,𝑡)²")
    end
    if todo["plot_return_curves"]
        ense,scrd = load_algo_state(rootdir)
        # Show return period curves estimated by both block maxima and peaks-over-threshold, using a range of block sizes and thresholds respectively. 
        block_lengths = Int64.([5,20]./dtsnap)
        threshold_ccdf_levels = NFr.(1 ./ 10 .^ [1,2,3,4,5])
        plot_return_curves(ense, scrd, alpm; plotdir, dtsnap, block_lengths, threshold_ccdf_levels)
    end
end



