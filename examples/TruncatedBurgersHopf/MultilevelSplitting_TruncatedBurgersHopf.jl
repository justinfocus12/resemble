include("./KuramotoSivashinsky.jl")
include("./Branching_KuramotoSivashinsky.jl")


struct KSMultilevelSplittingPhysicsParams{NFr<:Real} <: Resemble.AbstractPhysicsParams{NFr}
    branphpm::KSBranchingPhysicsParams{NFr}
    qoiname_target::Symbol
    qoiname_score::Symbol
    avgwindow_target::Int64
    avgwindow_score::Int64
end
function label(phpm::KSMultilevelSplittingPhysicsParams{NFr}) where NFr<:Real
    return @sprintf("%s\nSeverity: %s, 𝑊 = %.1f",label(phpm.branphpm),qoislabel_standard(phpm.qoiname_target), dtofds(phpm.avgwindow_target,phpm))
end
function label(alpm::Resemble.MultilevelSplittingParams{NFr},phpm::KSMultilevelSplittingPhysicsParams{NFr}) where NFr<:Real; return @sprintf("%s\n%s\nHorizon=%d×%.1f",label(phpm), Resemble.label(alpm), alpm.Ngen, dtofds(alpm.horizon_pergen,phpm)); end

function slug(phpm::KSMultilevelSplittingPhysicsParams{NFr}) where NFr<:Real
    return slug(phpm.branphpm)*"_"*String(phpm.qoiname_target)*"_avgwtg$(phpm.avgwindow_target)_avgwsc$(phpm.avgwindow_score)"
end

function Resemble.compute_membscore(membqois, alpm, phpm); return compute_score_target(membqois, alpm, phpm; is_score=true); end

function compute_target(membqois, alpm, phpm); return compute_score_target(membqois, alpm, phpm; is_score=false); end

function compute_score_target(membqois::NamedTuple, alpm::Resemble.MultilevelSplittingParams{NFr}, phpm::KSMultilevelSplittingPhysicsParams{NFr}; is_score::Bool) where {NFr<:Real}
    # collect ancestral line of qois 
    qoi_oft = begin
        phpm.qoiname_target == :Erm ? membqois[:Erm] : 
        phpm.qoiname_target == :Ept ? membqois[:Ept] : 
        error()
    end
    avgwindow = (is_score ? phpm.avgwindow_score : phpm.avgwindow_target)
    maxlag = min(avgwindow, length(qoi_oft)-1) 
    qoi_timeavg = reduce(+, (qoi_oft[(maxlag-lag+1):(end-lag)] for lag=0:maxlag)) ./ (1+avgwindow)
    if maxlag > 0
        qoi_timeavg = vcat(fill(NFr(NaN), maxlag)./(1+maxlag), qoi_timeavg)
    end
    if is_score
        qoi_timeavg[end] = NaN # to avoid duration-0 trajectories
        qoi_timeavg[1:(alpm.ast+alpm.astran)] .= NaN # to avoid trying to split a too-early peak 
    end
    return qoi_timeavg
end


# --------- Convenience -----------
vtor(numden::Vector{Int64}) = numden[1]//numden[2]
tofs(sime::Real, phpm::KSMultilevelSplittingPhysicsParams) = tofs(sime,phpm.branphpm)
soft(timestamp::Real, phpm::KSMultilevelSplittingPhysicsParams) = soft(timestamp,phpm.branphpm)
dtofds(dsime::Real, phpm::KSMultilevelSplittingPhysicsParams) = dtofds(dsime,phpm.branphpm)
dsofdt(dtimestamp::Real, phpm::KSMultilevelSplittingPhysicsParams) = dsofdt(dtimestamp,phpm.branphpm)
categorize_qoinames(alpm, phpm) = categorize_qoinames(alpm.branalpm, phpm.branphpm)

function Resemble.build_fdic(ense::Resemble.Ensemble, scrd::Resemble.MultilevelSplittingScorecard{NFr}, alpm::Resemble.MultilevelSplittingParams{NFr}, phpm::KSMultilevelSplittingPhysicsParams{NFr}, parentmemb::Int64, sime_split::Int64) where NFr<:Real
    bran = scrd.bran_by_memb[parentmemb]
    branense,_ = Resemble.get_subensemble(ense, scrd.membs_by_bran[bran])
    sime_term = Resemble.get_sime_term(parentmemb,ense)
    global_address = size(ense) + 1
    fdic = Resemble.build_fdic(
                      branense,
                      scrd.branscrds[bran], 
                      alpm.branalpm, 
                      phpm.branphpm, 
                      scrd.branrank_by_memb[parentmemb], 
                      sime_split,
                      sime_term,
                      global_address,
                      ense.memblist[parentmemb].fdic,
                     )
    return fdic
end

function Resemble.integrate_and_observe(home_bran::Int64, phpm::KSMultilevelSplittingPhysicsParams{NFr}, fdic::KSBranchingFDIC{NFr}, alpm::Resemble.MultilevelSplittingParams{NFr}) where NFr<:Real
    qois = Resemble.integrate_and_observe(phpm.branphpm, fdic, alpm.branalpm)
    return qois
end


function get_simdir(exptdir::String, phpm::KSMultilevelSplittingPhysicsParams, alpm::Resemble.MultilevelSplittingParams)
    simdir = joinpath(exptdir, slug(phpm.branphpm.kspm), slug(phpm), Resemble.slug(alpm))
    return simdir
end

function filepaths_traj_term(phpm::KSMultilevelSplittingPhysicsParams, memb::Int64, trajdir::String)
    # TODO outsourcethis file-naming function to a utility file shared by only KS components 
    traj_filepath = joinpath(trajdir,@sprintf("memb%d",memb),"traj.jld2")
    term_cond_filepath = joinpath(trajdir,@sprintf("memb%d",memb),"term_cond.jld2")
    return (; traj_filepath,term_cond_filepath)
end


function run_MultilevelSplitting_KS(config::Dict, i_coefcombo::Int64, rngseed_initcond_selection::Int64)
    todo = Dict{String,Bool}(
                             "overwrite_init" =>                0,
                             "overwrite_run" =>                 0,
                             "run" =>                           0,
                             "plot_spaghetti"  =>               1,
                             "plot_stats" =>                    1,
                             "plot_level_raising" =>            0,
                             "plot_larva" =>                    0,
                            )
    # TODO update config per command line args 
    # 
    # ===================
    #     constants 
    #     ---------
    NFr = getfield(Base, Symbol(config["NFr"]))
    vtor(numden::Vector{Int64}) = numden[1]//numden[2]
    Ncoef = length(config["coefcombos"][i_coefcombo])
    kspm = KSParams_custom(;
               NFr,
               (; (Symbol(config["coefnames"][i])=>
                   config["coefcombos"][i_coefcombo][i] 
                   for i=1:Ncoef)...
               )...,
               consmom = tuple(config["consmom"]...),
               dtstep = vtor(config["dtstep_numden"]),
           )
    branphpm = KSBranchingPhysicsParams{NFr}(;
                   kspm, 
                   dtsnap = vtor(config["dtsnap_numden"]),
                   toffset = vtor(config["toffset_numden"]),
                   pert_wavenums = config["pert_wavenums"],
                   pert_scale = config["pert_scale"],
                   qoiname_target = Symbol(config["qoiname_target"]),
               )
               
    phpm = KSMultilevelSplittingPhysicsParams(
                                              branphpm, 
                                              Symbol(config["qoiname_target"]),
                                              Symbol(config["qoiname_score"]),
                                              dsofdt(vtor(config["avgwindow_target_phys_numden"]), branphpm),
                                              dsofdt(vtor(config["avgwindow_score_phys_numden"]), branphpm),
                                             )
    branalpm = Resemble.BranchingParams{NFr}(; 
                                             nextsplitrule = Resemble.AdaptivelyRaiseLevel{NFr}(vtor(config["splitfrac_numden"])),
                                             
                                             qoinames=tuple(Symbol.(config["qoinames"])...)
                                            )
    alpm = Resemble.MultilevelSplittingParams(; 
                                              branalpm, 
                                              Nbran=config["Nbran"], 
                                              ast = dsofdt(vtor(config["ast_phys_numden"]), branphpm),
                                              astran = dsofdt(vtor(config["astran_phys_numden"]), branphpm),
                                              astprepeak=config["astprepeak"], 
                                              horizon = dsofdt(vtor(config["horizon_prepeak_phys_numden"]) + vtor(config["horizon_postpeak_phys_numden"]), phpm),
                                             )

    exptdir = config["exptdir"]
    simdir = get_simdir(exptdir, phpm, alpm) 
    initdir,trajdir,procdir,plotdir = joinpath.(Ref(simdir), ("init","traj","processed","plot"))
    for dir = [initdir,trajdir,procdir,plotdir]; mkpath(dir); end


    initfile = joinpath(initdir,"initinfo.jld2")
    if todo["run"]
        # =======================================================
        #                Running the algorithm 
        # =======================================================
        open(joinpath(simdir,"config.toml"), "w") do f
            TOML.print(f,config)
        end
        #  Define the initial conditions
        initinfo = let 
            if (!todo["overwrite_init"]) && isfile(initfile)
                initinfo = jldopen(initfile,"r") do f
                    return (; (Symbol(k)=>f[k] for k=keys(f))...)
                end
            else
                println("START: initial condition collection")
                confignt = (;
                            (Symbol(cfgkey)=>config[cfgkey] for cfgkey=["DS_simdir_presuf","qoitarget_cquantile","horizon_prepeak_phys_numden","horizon_postpeak_phys_numden","root_mingap_phys_numden","Nleaf_limit"])...,
                            :membduration=>dsofdt(NFr((vtor(config["horizon_prepeak_phys_numden"])+vtor(config["horizon_postpeak_phys_numden"]))), phpm),
                           )

                initinfo = initialize_fdics_scrds(
                                                  confignt, simdir, initdir, trajdir, alpm.branalpm, phpm.branphpm, alpm.Nbran
                                                  ;
                                                  qoitarget_spec=qois->compute_target(qois,alpm,phpm),
                                                  choose_times_randomly = false
                                                 )
                println("FINISH: initial condition collection")
            end
            initinfo
        end
        (; fdics_root,scrds_init,returnlevel_base,returnperiod_base,qoitarget_peaks,qoitarget_max) = initinfo
        Ninit = min(length(fdics_root), alpm.Nbran*config["Nrun"])
        Nrun = div(Ninit,alpm.Nbran)
        @assert Nrun >= 1
        simdirs_run = map(irun->joinpath(simdir,"run$(irun)"), 1:Nrun)
        initinfo = (; initinfo..., alpm.Nbran, Nrun, simdirs_run)
        jldopen(initfile, "w") do f
            for k = keys(initinfo); f[string(k)] = initinfo[k]; end
        end

        for irun = 1:Nrun
            println("============== starting run $(irun) ==================")
            # TODO copy global FDICs here 
            idx_init = collect((irun-1)*alpm.Nbran .+ (1:alpm.Nbran)) #TODO consider randomizing 
            changesimdir(filepath) = replace(filepath, simdir=>simdirs_run[irun])
            simdir_irun = simdirs_run[irun]
            for dirname = [initdir,simdir,trajdir]; mkpath(changesimdir(dirname)); end
            if (!todo["overwrite_run"]) && isfile(joinpath(simdir_irun, "ensemble.jld2")) && isfile(joinpath(simdir_irun,"scorecard.jld2"))
                ense,scrd = Resemble.load_algo_state(simdir_irun)
                Resemble.grow_capacity!.(scrd.branscrds, config["Nleaf_limit"]) 
            else
                mkpath(simdir_irun)
                (
                 fdics_root_irun
                ) = map(
                        iic->begin
                            fdicglob = fdics_root[iic]
                            fdic_root_irun = KSBranchingFDIC{NFr}(;
                                                                  # TODO corect the flat addressing!
                                                                  (; (kw=>getfield(fdicglob,kw) for kw=(:sime_init,:duration,:perts,:simes_pert))...)...,
                                                                  (; (kw=>changesimdir(getfield(fdicglob,kw)) for kw=(:simdir,:init_cond_filepath,:traj_filepath,:term_cond_filepath))...)...,
                                                                 )
                            cp(fdicglob.init_cond_filepath, fdic_root_irun.init_cond_filepath, force=true)
                            fdic_root_irun#,branense_irun
                        end,
                        idx_init
                       )

                ense,scrd = Resemble.initialize_ensemble(
                                                         scrds_init[idx_init], fdics_root_irun, alpm, phpm; 
                                                         scorelevel_base=returnlevel_base,
                                                         returnperiod_base,
                                                         rngseed=config["rngseed"], 
                                                         scorelevels_overbase = config["adaptive_scorelevels"] ? NFr[] : collect(range(returnlevel_base, qoitarget_max; length=config["Nscorelevels"]+1)[2:end]),
                                                        )
                Resemble.save_algo_state(ense, scrd, simdir)
            end

            Resemble.grow_capacity!.(scrd.branscrds, config["Nleaf_limit"])
            while !Resemble.terminate(ense, scrd, alpm, phpm) #size(ense) < Resemble.fullsize(scrd)
                println("PROGRESS: $(size(ense))/$(Resemble.fullsize(scrd))")
                Resemble.extend_ensemble!(ense, scrd, alpm, phpm)
                Resemble.save_algo_state(ense, scrd, simdir_irun)
            end
        end
    end

    if todo["plot_spaghetti"]
        Nrun, simdirs_run = jldopen(initfile,"r") do f; return f["Nrun"],f["simdirs_run"]; end
        for irun = 1:Nrun
            ense,scrd = Resemble.load_algo_state(simdirs_run[irun])
            Nmemb = size(ense)
            tsnapss = collect(map(memb->tofs.(Resemble.load_sime(memb, ense), Ref(phpm)), 1:Nmemb))

            thmax = Resemble.theme_ax(;labelinflation=1.2)
            thmleg = theme_legend()
            brangains = map(bran->maximum(scrd.membscore_peaks[scrd.membs_by_bran[bran]].-scrd.membscore_peaks[scrd.membs_by_bran[bran][1]]), 1:alpm.Nbran)
            gainorder = sortperm(brangains; rev=true)
            for bran = gainorder[1:min(4,alpm.Nbran)]
                fig = Figure(size=(450,250))
                lout = fig[1,1] = GridLayout()
                axtitle = @sprintf("Run #%d, Family #%d", irun, bran)
                ax = Axis(lout[1,1]; thmax..., xscale=identity, xlabel="𝑡", title=axtitle, ylabel="ℛ*", ylabelrotation=0)
                @infiltrate length(scrd.branscrds) < bran
                Resemble.plot_qoi_spaghetti!(
                                             ax, ense, scrd, alpm, 
                                             ; 
                                             qoispec = (membqois->Resemble.compute_membscore(membqois,alpm,phpm)),
                                             bran, tofs=(t->tofs(t,phpm)), dtofds=(dt->dtofds(dt,phpm)))
                hlines!(ax, scrd.scorelevels; color=:grey79)
                save(joinpath(plotdir,"spaghetti_run$(irun)_bran$(bran).png"), fig)
            end
            
        end
    end

    if todo["plot_level_raising"]
        ense,scrd = Resemble.load_algo_state(simdir)
    end

    if todo["plot_stats"]
        ense,scrd = Resemble.load_algo_state(simdir)
        initinfo = jldopen(initfile,"r") do f
            return (; (Symbol(k)=>f[k] for k=keys(f))...)
        end
        Nrun = initinfo.Nrun
        simdirs_run = initinfo.simdirs_run
        # --------- Compare to Body Statistics of DS ---------
        # TODO compute DS stats
        tailstats_ref = let
            # Get all the initial conditions 
            score_peaks_DS = initinfo.qoitarget_peaks
            ccdfcond_ref  = Resemble.CCDF_empirical(score_peaks_DS; xlo=initinfo.returnlevel_base)
            tailstats_ref = Resemble.TailStatistics(initinfo.returnperiod_base, NFr(alpm.horizon), ccdfcond_ref)
            tailstats_ref
        end
        statsfiles = map(irun->joinpath(procdir,@sprintf("stats_%s_run%d.jld2",phpm.qoiname_target,irun)),1:Nrun) 
        qoilabel=@sprintf("ℛ*:\n%s\n𝑊=%.1f", qoislabel_standard(phpm.qoiname_target), dtofds(phpm.avgwindow_target,phpm))
        figlabel = @sprintf("%s", Resemble.label(alpm, ds->dtofds(ds,phpm); shorthand=true))
        figfile=joinpath(plotdir,@sprintf("stats_%s_runall.png",phpm.qoiname_target))
        for irun = 1:Nrun
            ense,scrd = Resemble.load_algo_state(simdirs_run[irun])
            Resemble.compute_plot_tailstats(
                                        ense, scrd, alpm, 
                                        ;
                                        qoitarget_spec=qois->compute_target(qois,alpm,phpm),
                                        qoilabel, figlabel, 
                                        statsfile=statsfiles[irun],
                                        figfile=joinpath(plotdir,@sprintf("stats_%s_run%d.png",phpm.qoiname_target,irun)),
                                        tailstats_ref,
                                        dtofds=(ds->dtofds(ds,phpm)), 
                                        labelinflation=1.2
                                       )
        end
        Resemble.plot_aggregate_tailstats(alpm; statsfiles, qoilabel, figlabel, figfile, tailstats_ref, replot=true, dtofds=(ds->dtofds(ds,phpm)), labelinflation=1.2)
    end
end

function main_ksms()
    config = TOML.parsefile("config_MultilevelSplitting.toml")
    for i_coefcombo = [1]
        println("=========\nBeginning combo $(i_coefcombo)\n=======")
        for ast_phys_numden = [[7,1],[15,2],[8,1],[17,2],[9,1],[19,2]][3:3]
            config["ast_phys_numden"] = ast_phys_numden
            run_MultilevelSplitting_KS(config, i_coefcombo, 2229)
        end
    end
end
#=
=#
