include("./TruncatedBurgersHopf.jl")
import Resemble

Base.@kwdef struct TBHDirectSimulationPhysicsParams{NFr<:Real} <: Resemble.AbstractPhysicsParams{NFr}
    # Just a container 
    tbhpm::TBHParams{NFr}
    dtsnap::Rational{Int64}
    toffset::Rational{Int64}
end
function slug(phpm::TBHDirectSimulationPhysicsParams{NFr}) where NFr<:Real
    s = @sprintf("toff%do%d_dtsn%do%d", phpm.toffset.num, phpm.toffset.den, phpm.dtsnap.num, phpm.dtsnap.den);
    return s 
end

function label(phpm::TBHDirectSimulationPhysicsParams{NFr}) where NFr<:Real
    return "" # not an intersting-to-label object
end

Base.@kwdef struct TBHDirectSimulationFDIC{NFr<:Real} <: Resemble.AbstractMemberFDIC 
    sime_init::Int64
    duration::Int64
    simdir::String
    init_cond_filepath::Union{Nothing,String} # this might be perturbed before running the simulation. 
    traj_filepath::String # trajectory (maybe reduced version) 
    term_cond_filepath::String # Restart file 
end

Resemble.get_sime_init(fdic::TBHDirectSimulationFDIC{NFr}) where NFr<:Real = fdic.sime_init
Resemble.get_duration(fdic::TBHDirectSimulationFDIC{NFr}) where NFr<:Real = fdic.duration


function Resemble.integrate_and_observe(fdic::TBHDirectSimulationFDIC{NFr}, phpm::TBHDirectSimulationPhysicsParams{NFr}, alpm::Resemble.DirectSimulationParams{NFr}) where NFr<:Real
    tbhpm = phpm.tbhpm
    uok_init,umom_init = jldopen(fdic.init_cond_filepath,"r") do f
        return f["uok"],f["umom"]
    end
    duration = Resemble.get_duration(fdic)
    tsnaps = phpm.toffset .+ phpm.dtsnap*(Resemble.get_sime_init(fdic) .+ collect(0:duration))
    Nstep_persnap = ceil(Int64, phpm.dtsnap/tbhpm.dtstep)
    uoksnaps = zeros(Complex{NFr}, (tbhpm.Kx+1,length(tsnaps)))
    umomsnaps = zeros(NFr, (3,length(tsnaps)))
    uok_term = zeros(Complex{NFr}, tbhpm.Kx+1)
    umom_term = zeros(NFr, 3)
    t_init_real = NFr(phpm.toffset + phpm.dtsnap*Resemble.get_sime_init(fdic))
    qois_oft,sim = integrate_and_observe!(uoksnaps, umomsnaps, uok_term, umom_term, uok_init, umom_init, t_init_real, Nstep_persnap, 0, tbhpm, qoisfun_standard, Returns(nothing), NFr[])
    qois = Dict{Symbol,Vector{NFr}}()
    for (i_qoiname,qoiname) in enumerate(qoinames_standard())
        qois[qoiname] = qois_oft[i_qoiname,:]
    end
    # ---------- save the simulation --------------
    mkpath(dirname(fdic.traj_filepath))
    jldopen(fdic.traj_filepath, "w") do f
        f["uoksnaps"] = uoksnaps
        f["umomsnaps"] = umomsnaps
        f["tsnaps"] = tsnaps
    end
    # ---------- save the end state --------------
    mkpath(dirname(fdic.term_cond_filepath))
    jldopen(fdic.term_cond_filepath, "w") do f
        f["uok"] = getuok(sim)
        f["umom"] = sim.umom
        f["t"] = tsnaps[duration+1]
    end
    return qois
end

# --------- Convenience -----------
vtor(numden::Vector{Int64}) = numden[1]//numden[2]
tofs(sime::Real, phpm::TBHDirectSimulationPhysicsParams) = phpm.toffset + sime * phpm.dtsnap
soft(timestamp::Real, phpm::TBHDirectSimulationPhysicsParams) = round(Int64, (timestamp-phpm.toffset)/phpm.dtsnap)
dtofds(dsime::Real, phpm::TBHDirectSimulationPhysicsParams) = dsime * phpm.dtsnap
dsofdt(dtimestamp::Real, phpm::TBHDirectSimulationPhysicsParams) = round(Int64, dtimestamp/phpm.dtsnap)

categorize_qoinames(alpm, phpm) = categorize_qoinames(alpm.branalpm, phpm.branphpm)

function Resemble.build_fdic_from_parent(ense::Resemble.Ensemble, scrd::Resemble.DirectSimulationScorecard{NFr}, phpm::TBHDirectSimulationPhysicsParams{NFr}, alpm::Resemble.DirectSimulationParams{NFr}) where NFr<:Real
    Nmemb = Resemble.size(ense) 
    fdic_parent = ense.memblist[Nmemb].fdic
    simdir = fdic_parent.simdir
    trajdir = joinpath(simdir, "traj")
    init_cond_filepath = fdic_parent.term_cond_filepath
    (; traj_filepath, term_cond_filepath) = filepaths_traj_term(Nmemb+1, trajdir)
    sime_init = Resemble.get_sime_init(fdic_parent) + Resemble.get_duration(fdic_parent)
    duration = Resemble.get_duration(fdic_parent) # TODO adaptively update durations if need arises 
    fdic = TBHDirectSimulationFDIC{NFr}(; simdir=fdic_parent.simdir, sime_init, duration, init_cond_filepath, traj_filepath, term_cond_filepath)
    return fdic
end

function get_simdir(exptdir::String, alpm::Resemble.DirectSimulationParams, phpm::TBHDirectSimulationPhysicsParams)
    simdir = joinpath(exptdir, slug(phpm.tbhpm), Resemble.slug(alpm), slug(phpm))
    return simdir
end
function filepaths_traj_term(memb::Int64, trajdir::String)
    traj_filepath = joinpath(trajdir,@sprintf("memb%d",memb),"traj.jld2")
    term_cond_filepath = joinpath(trajdir,@sprintf("memb%d",memb),"term_cond.jld2")
    return (; traj_filepath,term_cond_filepath)
end


function run_DirectSimulation_TBH(config::Dict, ) #; Ta::Real=1, Gr::Real, Kg::Real, consmom::NTuple{3,Bool})
    todo = Dict{String,Bool}(
                             "overwrite" =>                     0,
                             "run" =>                           0,
                             "plot_spaghetti_qoi" =>            0,
                             "plot_hovmoller" =>                1,
                             "compute_plot_tailstats" =>        0,
                             "compute_plot_bodystats" =>        0,
                            )

    # ===================
    #     constants 
    #     --------
    NFr = getfield(Base, Symbol(config["NFr"]))
    vtor(numden::Vector{Int64}) = numden[1]//numden[2]
    tbhpm = TBHParams{NFr}(; Kx=config["Kx"], consmom=tuple(config["consmom"]...), dtstep=vtor(config["dtstep_numden"]))
    phpm = TBHDirectSimulationPhysicsParams(;
                                           tbhpm, 
                                           dtsnap = vtor(config["dtsnap_numden"]),
                                           toffset = vtor(config["toffset_numden"]),
                                          )
    timescale = vtor(config["timescale_phys_numden"])
    # ========================================
    #    Define the algorithmic parameters 
    alpm = Resemble.DirectSimulationParams{NFr}(;
                                                qoinames=tuple(Symbol.(config["qoinames"])...),
                                               )
    
    # ------------------------------
    simdir = get_simdir(config["exptdir"], alpm, phpm)
    trajdir = joinpath(simdir, "traj")
    procdir = joinpath(simdir,"processed")
    plotdir = joinpath(simdir, "plot")
    mkpath(simdir)
    mkpath(trajdir)
    mkpath(procdir)
    mkpath(plotdir)
    # =======================================================
    #                Running the algorithm 
    # =======================================================
    if todo["run"]
        if (!todo["overwrite"]) && isfile(joinpath(simdir, "ensemble.jld2")) && isfile(joinpath(simdir,"scorecard.jld2"))
            ense,scrd = Resemble.load_algo_state(simdir)
        else
            # Here, seed or handcraft an initial condition.  
            # TODO wrap the below intermediate junk into a let block to isolate scope 
            init_cond_filepath = joinpath(trajdir,"preroot.jld2")
            rng = Random.MersenneTwister(4766)
            uok_seeded = zeros(Complex{NFr}, tbhpm.Kx+1)
            Random.rand!(rng, @view(uok_seeded[2:3]))
            uok_seeded .*= 0.05
            umom_seeded = [real(uok_seeded[1]), meansquaredev(uok_seeded), meancubedev(uok_seeded)]
            duration_spinup = vtor(config["duration_spinup_numden"])
            Nstep_spinup = round(Int64, duration_spinup/tbhpm.dtstep)
            t_spinup_init = -duration_spinup
            t_spinup_term = NFr(0) #t_spinup_init + Nstep_spinup*tbhpm.dtstep
            uoksnaps_spinup,umom_spinup,sim_spinup = integrate(uok_seeded, umom_seeded, NFr(t_spinup_init), Nstep_spinup, Int64(phpm.dtsnap//tbhpm.dtstep), 0, tbhpm)
            jldopen(init_cond_filepath,"w") do f
                f["uok"] = getuok(sim_spinup)
                f["umom"] = sim_spinup.umom
                f["t"] = t_spinup_term
            end
            traj_filepath,term_cond_filepath = filepaths_traj_term(1, trajdir)
            fdic_root = TBHDirectSimulationFDIC{NFr}(; 
                                                    simdir=simdir,
                                                    sime_init=0,
                                                    duration=dsofdt(vtor(config["duration_chunk_numden"]), phpm),
                                                    init_cond_filepath,
                                                    traj_filepath,
                                                    term_cond_filepath,
                                                   )
            ense,scrd = Resemble.initialize_ensemble(fdic_root, alpm, phpm)
            Resemble.save_algo_state(ense, scrd, simdir)
        end

        while Resemble.size(ense) < config["Nchunk"]
            println("Ensemble is $(Resemble.size(ense))/$(config["Nchunk"]) grown")
            Resemble.extend_ensemble!(ense, scrd, alpm, phpm, trajdir)
            Resemble.save_algo_state(ense, scrd, simdir)
        end
    end
    # =======================================================
    #                Postprocessing and visualization 
    # =======================================================
    ense,scrd = Resemble.load_algo_state(simdir)
    if todo["plot_hovmoller"]
        Nmemb = Resemble.size(ense)
        timescale2plot = 3*timescale #min(maximum(values(tdecors))*50, minimum(values(tdecors))*500)
        duration_spinup = vtor(config["duration_spinup_numden"])
        # ---------------------- Hovmollers -----------------------
        t_inits = [tofs(ense.memblist[memb].sime_init, phpm) for memb=1:Nmemb]
        tmin,tmax = t_inits[end]-4*timescale2plot,t_inits[end]
        membmin = 36 #Nmemb #max(1,searchsortedlast(t_inits,tmin))
        membmax = 36 #Nmemb #max(1,searchsortedlast(t_inits,tmax))
        membs_to_hov = collect(membmin:membmax)

        plot_hov_trace(
                       [ense.memblist[memb].fdic.traj_filepath for memb=membs_to_hov],
                       joinpath(plotdir, @sprintf("hov%s.png", join(string.(membs_to_hov), "-"))),
                       tmin, tmax; 
                       x_targets_perpi=[1//1], 
                       tbhpmlabel=label(tbhpm)
                      )
    end
    if todo["plot_spaghetti_qoi"] 
        Nmemb = Resemble.size(ense)
        timescale2plot = 60 #min(maximum(values(tdecors))*50, minimum(values(tdecors))*500)
        duration_spinup = vtor(config["duration_spinup_numden"])
        tmin,tmax = duration_spinup .+ [0, timescale2plot]
        for (qoigroupname,qoinames) = (("E",(:Ept,:Erm,:Egm)),("u",(:upt,:urm,:ugm)))
            thmax = theme_ax()
            thmleg = theme_legend()
            fig = Figure(size=(600,400))
            lout = fig[1,1] = GridLayout()
            ax = Axis(lout[1,1]; thmax..., xscale=identity, xlabel="𝑡", title=@sprintf("%s", title=label(tbhpm)))
            Resemble.plot_spaghettus_qoi!(ax, qoinames, qoislabel_standard.(qoinames; label_field=false), ense, scrd, alpm, s->tofs(s,phpm), ds->dtofds(ds,phpm), tmin, tmax)
            leg = Legend(lout[1,2], ax, qoislabel_standard(qoinames[1], label_region=false)*" mean over"; thmleg...)
            save(joinpath(plotdir,"spaghetti_$(qoigroupname).png"), fig)
        end
    end
    if todo["compute_plot_bodystats"]
        for qoiname = [:Ept]
            qoi = Resemble.load_qoi(ense, scrd, qoiname)
            ts = dtofds.(Resemble.load_simerange(ense, scrd))
            duration_spinup = vtor(config["duration_spinup_numden"])
            it0 = searchsortedfirst(ts, duration_spinup)
            qoi = qoi[it0+1:end]
            ts = ts[it0+1:end]
            @infiltrate

            avgwindows = dsofdt.(vtor.(config["avgwindows_phys_numden"]), Ref(phpm))
            qoi_timeavgs = map(avgwindow->reduce(.+, [qoi[avgwindow+1-lag:end-lag] for lag=0:avgwindow])./(1+avgwindow), avgwindows)
            Resemble.compute_plot_bodystats(
                                            qoi_timeavgs, ense, scrd;
                                            dtofds=ds->dtofds(ds,phpm), 
                                            bodystatsfile=joinpath(procdir,"bodystats_$(qoiname).jld2"),
                                            figfile=joinpath(plotdir,"bodystats_$(qoiname).png"),
                                            qoigrouplabel=qoislabel_standard(qoiname; label_region=true),
                                            qoilabels=[@sprintf("𝑊 = %.1f", dtofds(avgwindow,phpm)) for avgwindow=avgwindows],
                                            title=label(tbhpm),
                                            recompute=true,
                                            replot=true
                                           )
        end

    end
    if todo["compute_plot_tailstats"]
        # Show return period curves estimated by both block maxima and peaks-over-threshold, using a range of block sizes and thresholds respectively. 
        # EVT and empirical analysis on the same plot 
        for qoiname = [:Ept]
            qoiname_peak = qoiname*:_peak
            qoisnaps = Resemble.load_qoi(ense, scrd, qoiname)
            ts = dtofds.(Resemble.load_simerange(ense, scrd), Ref(phpm))
            duration_spinup = vtor(config["duration_spinup_numden"])
            it0 = searchsortedfirst(ts, duration_spinup)
            qoisnaps = qoisnaps[it0+1:end]
            ts = ts[it0+1:end]
            avgwindows = dsofdt.(vtor.(config["avgwindows_phys_numden"]), Ref(phpm))

            for avgwindow in avgwindows
                qoisnaps_tavg = reduce(.+, (qoisnaps[avgwindow-lag+1:end-lag] for lag=0:avgwindow))./(avgwindow.+1)
                Resemble.compute_plot_tailstats(
                                            qoisnaps_tavg; 
                                            dtofds=ds->dtofds(ds,phpm), 
                                            blocksizes=dsofdt.(vtor.(config["blocksizes_phys_numden"]), Ref(phpm)),
                                            figfile=joinpath(plotdir,"stats_$(String(qoiname_peak))_avgw$(avgwindow).png"), 
                                            tailstatsfile=joinpath(procdir,"stats_$(String(qoiname_peak))_avgw$(avgwindow).jld2"),
                                            title=label(phpm.tbhpm),
                                            qoilabel=@sprintf("%s, 𝑊=%.1f", qoislabel_standard(qoiname), dtofds(avgwindow,phpm)),
                                            recompute=true,
                                            replot=true,
                                            pause=(avgwindow==450),
                                           )
            end
        end
        

        #Resemble.plot_return_curves(ense, scrd, alpm; plotdir, dtsnap, blocksizes, threshold_ccdf_levels)
    end
end

function main_dstbh()
    config = TOML.parsefile("config_DirectSimulation_TruncatedBurgersHopf.toml")
    run_DirectSimulation_TBH(config)
end



