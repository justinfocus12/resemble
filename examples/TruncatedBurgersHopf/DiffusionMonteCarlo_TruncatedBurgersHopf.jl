include("./TruncatedBurgersHopf.jl")
include("./Branching_TruncatedBurgersHopf.jl")


Base.@kwdef struct TBHDiffusionMonteCarloPhysicsParams{NFr<:Real} <: Resemble.AbstractPhysicsParams{NFr}
    branphpm::TBHBranchingPhysicsParams{NFr}
    qoiname_target::Symbol 
    qoiname_score::Symbol
    avgwindow_target::Int64
    avgwindow_score::Int64
end
function label(phpm::TBHDiffusionMonteCarloPhysicsParams{NFr}) where NFr<:Real; return @sprintf("%s\nSeverity: %s, 𝑊 = %.1f",label(phpm.branphpm),qoislabel_standard(phpm.qoiname_target), dtofds(phpm.avgwindow_target,phpm)); end
function label(alpm::Resemble.DiffusionMonteCarloParams{NFr},phpm::TBHDiffusionMonteCarloPhysicsParams{NFr}) where NFr<:Real; return @sprintf("%s\n%s, 𝑇 = %d×%.1f",label(phpm), Resemble.label(alpm), alpm.Ngen, dtofds(alpm.horizon_pergen,phpm)); end

function slug(phpm::TBHDiffusionMonteCarloPhysicsParams{NFr}) where NFr<:Real; return slug(phpm.branphpm)*"_"*String(phpm.qoiname_target)*"_avgwtg$(phpm.avgwindow_target)_avgwsc$(phpm.avgwindow_score)"; end

function Resemble.compute_membscore(membqois, alpm, phpm); return compute_score_target(membqois, alpm, phpm; is_score=true); end

function compute_target(membqois, alpm, phpm); return compute_score_target(membqois, alpm, phpm; is_score=false); end

function compute_score_target(membqois::NamedTuple, alpm::Resemble.DiffusionMonteCarloParams{NFr}, phpm::TBHDiffusionMonteCarloPhysicsParams{NFr}; is_score::Bool) where {NFr<:Real}
    # collect ancestral line of qois 
    qoi_oft = begin
        phpm.qoiname_target == :Egm ? membqois[:Egm] : 
        phpm.qoiname_target == :Erm ? membqois[:Erm] : 
        phpm.qoiname_target == :Ept ? membqois[:Ept] : 
        error()
    end
    
    avgwindow = (is_score ? phpm.avgwindow_score : phpm.avgwindow_target)
    maxlag = min(avgwindow, length(qoi_oft)-1) 
    qoi_timeavg = Resemble.rollsum(qoi_oft, 1+maxlag)./(1+maxlag)
    return qoi_timeavg
end




# --------- Convenience -----------
vtor(numden::Vector{Int64}) = numden[1]//numden[2]
tofs(sime::Real, phpm::TBHDiffusionMonteCarloPhysicsParams) = tofs(sime,phpm.branphpm)
soft(timestamp::Real, phpm::TBHDiffusionMonteCarloPhysicsParams) = soft(timestamp,phpm.branphpm)
dtofds(dsime::Real, phpm::TBHDiffusionMonteCarloPhysicsParams) = dtofds(dsime,phpm.branphpm)
dsofdt(dtimestamp::Real, phpm::TBHDiffusionMonteCarloPhysicsParams) = dsofdt(dtimestamp,phpm.branphpm)
categorize_qoinames(alpm, phpm) = categorize_qoinames(alpm.branalpm, phpm.branphpm)

function Resemble.build_fdic(ense::Resemble.Ensemble, scrd::Resemble.DiffusionMonteCarloScorecard{NFr}, alpm::Resemble.DiffusionMonteCarloParams{NFr}, phpm::TBHDiffusionMonteCarloPhysicsParams{NFr}, parentmemb::Int64, sime_split::Int64) where NFr<:Real
    bran = scrd.bran_by_memb[parentmemb]
    branense,_ = Resemble.get_subensemble(ense, scrd.membs_by_bran[bran])
    sime_term = sime_split + alpm.horizon_pergen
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


function Resemble.integrate_and_observe(home_bran::Int64, phpm::TBHDiffusionMonteCarloPhysicsParams{NFr}, fdic::TBHBranchingFDIC{NFr}, alpm::Resemble.DiffusionMonteCarloParams{NFr}) where NFr<:Real
    qois = Resemble.integrate_and_observe(phpm.branphpm, fdic, alpm.branalpm)
    return qois
end

function get_simdir(exptdir::String, phpm::TBHDiffusionMonteCarloPhysicsParams, alpm::Resemble.DiffusionMonteCarloParams)
    simdir = joinpath(exptdir, slug(phpm.branphpm.tbhpm), slug(phpm), Resemble.slug(alpm))
    return simdir
end

function filepaths_traj_term(phpm::TBHDiffusionMonteCarloPhysicsParams, memb::Int64, trajdir::String)
    # TODO outsourcethis file-naming function to a utility file shared by only TBH components 
    traj_filepath = joinpath(trajdir,@sprintf("memb%d",memb),"traj.jld2")
    term_cond_filepath = joinpath(trajdir,@sprintf("memb%d",memb),"term_cond.jld2")
    return (; traj_filepath,term_cond_filepath)
end
function run_DiffusionMonteCarlo_TBH(config::Dict)
    todo = Dict{String,Bool}(
                             "overwrite_init" =>                0,
                             "overwrite_run" =>                 0,
                             "run" =>                           1,
                             "plot_spaghetti"  =>               1,
                             "plot_stats" =>                    1,
                            )
    # 
    # ===================
    #     constants 
    #     ---------
    NFr = getfield(Base, Symbol(config["NFr"]))
    tbhpm = TBHParams{NFr}(; Kx=config["Kx"], consmom=tuple(config["consmom"]...), dtstep=vtor(config["dtstep_numden"]))
    branphpm = TBHBranchingPhysicsParams{NFr}(;
                   tbhpm, 
                   dtsnap = vtor(config["dtsnap_numden"]),
                   toffset = vtor(config["toffset_numden"]),
                   pert_wavenums = config["pert_wavenums"],
                   pert_scale = config["pert_scale"],
                   qoiname_target = Symbol(config["qoiname_target"]),
               )
               
    phpm = TBHDiffusionMonteCarloPhysicsParams(
                                              branphpm, 
                                              Symbol(config["qoiname_target"]),
                                              Symbol(config["qoiname_score"]),
                                              dsofdt(vtor(config["avgwindow_target_phys_numden"]), branphpm),
                                              dsofdt(vtor(config["avgwindow_target_phys_numden"])//config["Ngen"], branphpm),
                                             )
    branalpm = Resemble.BranchingParams{NFr}(; 
                                             nextsplitrule = Resemble.ExponentialTilt(NFr(config["inversetemp"])), # TODO make this a property fo the outer algorithm
                                             
                                             qoinames=tuple(Symbol.(config["qoinames"])...)
                                            )
    alpm = Resemble.DiffusionMonteCarloParams(; 
                                              branalpm, 
                                              Nbran=config["Nbran"], 
                                              horizon_pergen = dsofdt((vtor(config["horizon_prepeak_phys_numden"]) + vtor(config["horizon_postpeak_phys_numden"]))//config["Ngen"], phpm),
                                              Ngen=config["Ngen"],
                                             )
    exptdir = config["exptdir"]
    simdir = get_simdir(exptdir, phpm, alpm) 
    initdir,trajdir,procdir,plotdir = joinpath.(Ref(simdir), ("init","traj","processed","plot"))
    for dir = [initdir,trajdir,procdir,plotdir]; mkpath(dir); end


    initfile = joinpath(initdir,"initinfo.jld2")
    function get_idx_init(irun); return collect((irun-1)*alpm.Nbran .+ (1:alpm.Nbran)); end 
    DS_simdir = joinpath(config["DS_simdir_presuf"][1], slug(tbhpm), config["DS_simdir_presuf"][2])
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
                #global_addresses = tuple(vec(collect(1:alpm.Nbran)*ones(Int64,config["Nrun"])')...)
                qoifuns = qoifuns_standard(NFr)
                qoifun_target = qoisnaps->compute_target(qoisnaps, alpm, phpm) #qoisnaps[phpm.qoiname_target]
                horizon_phys = vtor(config["horizon_prepeak_phys_numden"])+vtor(config["horizon_postpeak_phys_numden"])
                mingap_phys = horizon_phys//2
                initinfo = initialize_fdics_scrds(
                                                  alpm.branalpm,
                                                  phpm.branphpm,
                                                  vtor(config["horizon_prepeak_phys_numden"]),
                                                  vtor(config["horizon_postpeak_phys_numden"]),
                                                  horizon_phys//alpm.Ngen,
                                                  mingap_phys,
                                                  DS_simdir,
                                                  initdir,
                                                  qoifuns,
                                                  qoifun_target,
                                                  phpm.qoiname_target,
                                                  NFr(config["qoicquant_target"]),
                                                  alpm.Nbran,
                                                  ;
                                                  Nmemb_DS=360,
                                                 )
                println("FINISH: initial condition collection")
            end
            initinfo
        end
        (; fdics_root,scrds_init,returnlevel_base,returnperiod_base,qoitarget_segments,qoisnaps_segments) = initinfo
        Ninit = min(length(fdics_root), alpm.Nbran*config["Nrun"])
        Nrun = div(Ninit,alpm.Nbran)
        @assert Nrun >= 1
        Nrun = div(Ninit,alpm.Nbran)
        simdirs_run = map(irun->joinpath(simdir,"run$(irun)"), 1:Nrun)
        initinfo = (; initinfo..., alpm.Nbran, Nrun, simdirs_run)
        jldopen(initfile, "w") do f
            for k = keys(initinfo); f[string(k)] = initinfo[k]; end
        end

        for irun = 1:Nrun
            println("============== starting run $(irun) ==================")
            idx_init = get_idx_init(irun)
            changesimdir(filepath) = replace(filepath, simdir=>simdirs_run[irun]) # for running a subset of the FDICs collected into a self-contained, isolated run 
            simdir_irun = simdirs_run[irun]
            for dirname = [initdir,simdir,trajdir]; mkpath(changesimdir(dirname)); end
            if (!todo["overwrite_run"]) && isfile(joinpath(simdir_irun, "ensemble.jld2")) && isfile(joinpath(simdir_irun,"scorecard.jld2"))
                ense,scrd = Resemble.load_algo_state(simdir_irun)
            else
                mkpath(simdir_irun)
                (
                 fdics_root_irun
                ) = map(
                        bran->specify_fdic_filepaths(fdics_root[idx_init[bran]], simdir_irun, filepaths_traj_term(phpm, bran, changesimdir(trajdir))...),
                        1:alpm.Nbran
                       )
                ense,scrd = Resemble.initialize_ensemble(
                                                         scrds_init[idx_init], fdics_root_irun, alpm, phpm; 
                                                         returnperiod_base,
                                                         rngseed=config["rngseed"], 
                                                        )
                Resemble.save_algo_state(ense, scrd, simdir_irun)
            end

            while !Resemble.terminate(ense,scrd,alpm,phpm)
                println("PROGRESS: $(size(ense))/$(Resemble.fullsize(scrd,alpm))")
                Resemble.extend_ensemble!(ense, scrd, alpm, phpm)
                Resemble.save_algo_state(ense, scrd, simdir_irun)
            end
        end
    end
    if todo["plot_spaghetti"]
        thmax = Resemble.theme_ax(; labelinflation=1.75)
        qoisnaps_segments, Nrun, simdirs_run = jldopen(initfile,"r") do f; return f["qoisnaps_segments"],f["Nrun"],f["simdirs_run"]; end
        for irun = 1:Nrun
            idx_init = get_idx_init(irun)
            ense,scrd = Resemble.load_algo_state(simdirs_run[irun])
            fig = Figure(size=(600,500))
            lout = fig[1,1] = GridLayout()
            Nbranplot = min(alpm.Nbran,4)
            ax1 = Axis(lout[1,1]; thmax..., xlabel="𝑡−𝑡₀", ylabel=@sprintf("θ\n𝑊=%.1f", dtofds(phpm.avgwindow_score,phpm)), ylabelrotation=0, yticklabelsvisible=true, title=@sprintf("%s", Resemble.label(alpm)), xlabelvisible=false, xticklabelsvisible=false, xticksvisible=false)
            #ax2 = Axis(lout[2,1]; thmax..., xlabel="𝑡−𝑡₀", ylabel="Target\n−DS target", ylabelrotation=0, yticklabelsvisible=true, xlabelvisible=false, xticklabelsvisible=false, xticksvisible=false)
            branmaxscores = map(bran->maximum(memb->maximum(filter(isfinite,scrd.membscores[memb])), scrd.membs_by_bran[bran]), 1:alpm.Nbran)
            branmaxtargets = fill(-NFr(Inf), alpm.Nbran)
            for memb = scrd.membs_by_gen[alpm.Ngen]
                bran = scrd.bran_by_memb[memb]
                qois_lineage = Resemble.get_qois_lineage(memb, ense, scrd, alpm, phpm)
                branmaxtargets[bran] = max(branmaxtargets[bran], maximum(filter(!isnan, compute_target(qois_lineage,alpm,phpm))))
            end

            branorder = reverse(sortperm(branmaxtargets))
            axsnoavg = map(ibran->Axis(lout[1+ibran,1]; thmax..., xlabel="𝑡−𝑡₀", ylabel="ℛ", ylabelrotation=0, yticklabelsvisible=true, xlabelvisible=(ibran==Nbranplot), xticklabelsvisible=(ibran==Nbranplot), xticksvisible=(ibran==Nbranplot), yticks=LinearTicks(3)), 1:Nbranplot)
            for (ibran,bran) in enumerate(branorder)
                membs = findall(==(bran),scrd.bran_by_memb)
                branense,vmap = Resemble.get_subensemble(ense,membs)
                branscrd = scrd.branscrds[bran]
                qoispec = map(memb->scrd.membscores[memb][end-alpm.horizon_pergen:end], membs) #membqois->Resemble.compute_membscore(membqois,alpm,phpm)
                uniformcolargs = (; color=:red, linewidth=0.5, alpha=0.25) #(; color=bran, colorrange=(1,alpm.Nbran), colormap=:lightrainbow)
                Resemble.plot_qoi_spaghetti!(ax1, branense, branscrd, alpm.branalpm; qoispec, tofs=s->tofs(s-Resemble.get_sime_init(1,branense),phpm), dtofds=ds->dtofds(ds,phpm), uniformcolargs)
                score_seg = Resemble.compute_membscore(qoisnaps_segments[idx_init[bran]], alpm, phpm)
                qoibasic_seg_DS = getfield(qoisnaps_segments[idx_init[bran]], phpm.qoiname_target)
                # plot the target 
                target_seg_DS = compute_target(qoisnaps_segments[idx_init[bran]], alpm, phpm)
                for memb = membs
                    target_memb = compute_target(Resemble.get_qois_lineage(memb, ense, scrd, alpm, phpm), alpm, phpm)
                    #lines!(ax2, dtofds.(0:length(target_memb)-1, Ref(phpm)), target_memb.-target_seg_DS[1:length(target_memb)]; uniformcolargs...)
                    #lines!(ax2, dtofds.(0:length(target_seg_DS)-1, Ref(phpm)), target_seg_DS; color=:black, )
                    # plot the basic observable 
                    qoibasic_memb = getfield(Resemble.get_qois_lineage(memb, ense, scrd, alpm, phpm), phpm.qoiname_target)
                    if ibran<=length(axsnoavg)
                        lines!(axsnoavg[ibran], dtofds.(0:length(qoibasic_memb)-1, Ref(phpm)), qoibasic_memb; color=:red)
                    end
                end
                #hlines!(ax2, 0; color=:black, linestyle=(:dash,:dense))
                if ibran<=Nbranplot
                    lines!(axsnoavg[ibran], dtofds.(0:length(qoibasic_seg_DS)-1, Ref(phpm)), qoibasic_seg_DS; color=:gray,) 
                end
            end
            linkyaxes!(axsnoavg...)
            rowsize!(lout, 1, Relative(1/2))
            #rowsize!(lout, 2, Relative(1/3))
            #rowgap!(lout, 1, 0)
            rowgap!.(Ref(lout), collect(2:nrows(lout)-1), 10)
            save(joinpath(plotdir, "spaghetti_run$(irun).png"), fig)
        end
    end
    if todo["plot_stats"]
        initinfo = jldopen(initfile,"r") do f
            return (; (Symbol(k)=>f[k] for k=keys(f))...)
        end
        Nrun = initinfo.Nrun
        simdirs_run = initinfo.simdirs_run
        # --------- Compare to Body Statistics of DS ---------
        # TODO compute DS stats
        tailstats_ref = let
            # Get all the initial conditions 
            score_peaks_DS = initinfo.qoitarget_peaks #[reduce(vcat, get_idx_init.(1:Nrun))]
            ccdfcond_ref  = Resemble.CCDF_empirical(score_peaks_DS; xlo=initinfo.returnlevel_base)
            tailstats_ref = Resemble.TailStatistics(initinfo.returnperiod_base, NFr(alpm.horizon_pergen*alpm.Ngen), ccdfcond_ref; use_poisson_approx=false)
            tailstats_ref
        end
        statsfiles = map(irun->joinpath(procdir,@sprintf("stats_%s_run%d.jld2",phpm.qoiname_target,irun)),1:Nrun) 
        qoilabel=@sprintf("ℛ*:\n%s\n𝑊=%.1f", qoislabel_standard(phpm.qoiname_target), dtofds(phpm.avgwindow_target, phpm))
        figlabel=Resemble.label(alpm)
        figfile=joinpath(plotdir,@sprintf("stats_%s_runall.png",phpm.qoiname_target))
        for irun = 1:Nrun
            ense,scrd = Resemble.load_algo_state(simdirs_run[irun])
            Resemble.compute_plot_tailstats(
                                            ense, scrd, alpm, 
                                            ;
                                            qoitarget_spec=qoi_lineage->compute_target(qoi_lineage,alpm,phpm),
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


function main_dmctbh()
    config = TOML.parsefile("config_DiffusionMonteCarlo_TruncatedBurgersHopf.toml")
    for inversetemp = [0,1000,2000,4000,5000,6000,7000,8000,16000][5:7]
        config["inversetemp"] = inversetemp
        for Nbran = [16,32][2]
            config["Nbran"] = Nbran
            run_DiffusionMonteCarlo_TBH(config)
        end
    end
end
