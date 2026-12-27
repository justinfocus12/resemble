
function build_fdic_from_parent(ense, scrd, phpm, alpm) end

Base.@kwdef struct DirectSimulationParams{NFr<:Real} <: AbstractAlgoParams
    qoinames::NTuple{Nqoi,Symbol} where Nqoi
end
function slug(alpm::DirectSimulationParams)
    s = @sprintf("DirectSimulation")
    return s
end

Base.@kwdef struct DirectSimulationScorecard{NFr<:Real} <: AbstractScorecard{NFr}
    qois::NamedTuple{qoinames,NTuple{Nqoi,Vector{Vector{NFr}}}} where {qoinames,Nqoi} # (quantity of interest, ensemble member, sime)
    sime_root::Int64  # sime for "snapshot time": (physical time) / (snapshot interval)
    durations::Vector{Int64} # 
    starts::Vector{Int64}
    stops::Vector{Int64}
end
function DirectSimulationScorecard(alpm::DirectSimulationParams{NFr}, sime_root::Int64, ) where NFr<:Real
    qois = (; (qn=>Vector{Vector{NFr}}([]) for qn=alpm.qoinames)...)
    durations = Vector{Int64}([])
    starts = Vector{Int64}([])
    stops = Vector{Int64}([])
    return DirectSimulationScorecard{NFr}(; qois, sime_root, durations, starts, stops)
end

function initialize_ensemble(fdic_root::AbstractMemberFDIC, alpm::DirectSimulationParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    ense = Ensemble()
    scrd = DirectSimulationScorecard(alpm, get_sime_init(fdic_root))
    evolve_algo_state!(ense, scrd, fdic_root, alpm, phpm; parentmemb=nothing)
    return ense, scrd
end


function extend_ensemble!(ense::Ensemble, scrd::DirectSimulationScorecard{NFr}, alpm::DirectSimulationParams{NFr}, phpm::AbstractPhysicsParams{NFr}, trajdir::String) where NFr<:Real
    Nmemb = size(ense)
    @assert Nmemb>0
    parentmemb = Nmemb
    fdic_parent = ense.memblist[parentmemb].fdic
    fdic = build_fdic_from_parent(ense, scrd, phpm, alpm)
    @assert get_sime_init(fdic) == get_sime_init(fdic_parent) + get_duration(fdic_parent)
    evolve_algo_state!(ense, scrd, fdic, alpm, phpm; parentmemb)
end

function evolve_algo_state!(ense::Ensemble, scrd::DirectSimulationScorecard{NFr}, fdic::AbstractMemberFDIC, alpm::DirectSimulationParams, phpm::AbstractPhysicsParams; parentmemb::Ornt{Int64}) where NFr<:Real
    # ---------- the main computation happens here ---------
    qois = integrate_and_observe(fdic, phpm, alpm) 
    # ------------------------------------------------------
    for qoiname = alpm.qoinames
        push!(scrd.qois[qoiname], qois[qoiname])
    end
    sime_init = get_sime_init(fdic)
    duration = get_duration(fdic)
    push!(scrd.durations, duration)
    push!(scrd.starts, sime_init)
    push!(scrd.stops, sime_init+duration)
    add_member!(ense, EnsembleMember(fdic, sime_init, duration); parentmemb)
end

# ----------- Post-analysis methods --------------



function load_simerange(ense::Ensemble, scrd::DirectSimulationScorecard{NFr}) where NFr<:Real
    return collect(range(scrd.starts[1], scrd.stops[end]; step=1))
end

function load_qoi(ense::Ensemble, scrd::DirectSimulationScorecard{NFr}, qoiname::Symbol) where NFr<:Real
    return reduce(vcatclip, scrd.qois[qoiname])
end
function load_qois(ense::Ensemble, scrd::DirectSimulationScorecard{NFr}; qoinames::Ornt{NTuple{Nqoi,Symbol}}=nothing) where {NFr<:Real,Nqoi}
    qoinames = something(qoinames, keys(scrd.qois))
    return (; (qoiname=>load_qoi(ense,scrd,qoiname) for qoiname=qoinames)...)
end

function load_qoi_adhoc_scalar(ense::Ensemble; load_observable_fun::Function,)
    obsmemb(memb) = load_observable_fun(ense.memblist[memb].fdic)
    return reduce(vcatclip, obsmemb.(1:size(ense)))
end

function load_qoi_adhoc_tensor(ense::Ensemble; load_observable_fun::Function, dim=nothing)
    obsmemb(memb) = load_observable_fun(ense.memblist[memb].fdic)
    catfun = (q1,q2) -> catclip(q1, q2; dim)
    return reduce(catfun, obsmemb.(1:size(ense)))
end

function plot_spaghettus_qoi!(ax::Axis, qoinames::NTuple{Nqoi,Symbol}, qoilabels::NTuple{Nqoi,String}, ense::Ensemble, scrd::DirectSimulationScorecard{NFr}, alpm::DirectSimulationParams{NFr}, tofs::Function, dtofds::Function, tmin::Real, tmax::Real) where {NFr<:Real,Nqoi}
    qois = load_qois(ense, scrd)
    timestamps = tofs.(load_simerange(ense, scrd))
    itmin = searchsortedfirst(timestamps, tmin)
    itmax = searchsortedlast(timestamps, tmax)
    for (i_qoiname,qoiname) in enumerate(qoinames)
        colargs = (; color=i_qoiname, colormap=:managua, colorrange=length(qoinames).*(0,1))
        lines!(ax,timestamps[itmin:itmax], qois[qoiname][itmin:itmax]; colargs..., label=qoilabels[i_qoiname],) 
    end
    return
end

function compute_plot_bodystats(
        qoi_timeavgs::Vector{Vector{NFr}},
        ense::Ensemble,
        scrd::DirectSimulationScorecard{NFr},
        ;
        dtofds::Function,
        bodystatsfile::String,
        figfile::String,
        qoigrouplabel::String,
        qoilabels::Vector{String},
        title=nothing,
        recompute::Bool=true,
        replot::Bool=true,
        avgwindows::Vector{Int64} = [0],
    ) where {NFr<:Real,}
    if recompute
        ccdfs = map(qoi_timeavg->Resemble.CCDF_empirical(qoi_timeavg,32), qoi_timeavgs)
        pdfs = map(Resemble.pdf_from_ccdf, ccdfs)
        jldopen(bodystatsfile,"w") do ff
            ff["ccdfs"] = ccdfs
            ff["pdfs"] = pdfs
        end
    end
    if replot
        ccdfs,pdfs = jldopen(bodystatsfile,"r") do ff; ff["ccdfs"],ff["pdfs"]; end
        midlevels(levs) = (levs[1:end-1].+levs[2:end])./2
        # Layout: PDF on top, CCDF on bottom
        thmax = theme_ax(; labelinflation=1.4)
        thmleg = theme_legend()
        fig = Figure(size=(450,400))
        lout = fig[1,1] = GridLayout()
        axpdf = Axis(lout[1,1]; thmax..., yscale=identity, title=title, xlabel=qoigrouplabel, xlabelvisible=false, xticklabelsvisible=false, ylabel="PDF")
        axccdf = Axis(lout[2,1]; thmax..., yscale=log10, title, titlevisible=false, xlabel=qoigrouplabel, ylabel="CCDF")
        maxspdf = zeros(NFr,length(qoi_timeavgs))
        minpdf = NFr(Inf)
        minccdf = NFr(Inf)
        for i_qoi = 1:length(qoi_timeavgs)
            colargs = (; color=i_qoi,colormap=:managua,colorrange=length(qoi_timeavgs).*(0,1),linewidth=2)
            lines!(axpdf, midlevels(ccdfs[i_qoi].levels), pdfs[i_qoi]; colargs..., label=qoilabels[i_qoi])
            lines!(axccdf, ccdfs[i_qoi].levels, ccdfs[i_qoi].excprobs; colargs..., label=qoilabels[i_qoi])
            minpdf = min(minpdf,minimum(filter(>(0), pdfs[i_qoi])))
            maxspdf[i_qoi] = maximum(pdfs[i_qoi])
            minccdf = min(minccdf,minimum(filter(>(0), ccdfs[i_qoi].excprobs)))
        end
        ylims!(axpdf, 0, min(maximum(maxspdf), 3*minimum(maxspdf)))
        ylims!(axccdf, minccdf, 1)
        axislegend(axpdf, qoigrouplabel; position=:rt, thmleg...)
        #leg = Legend(lout[1,2], axpdf, qoigrouplabel; thmleg...)
        rowgap!(lout, 1, 10)
        save(figfile, fig)
    end
end


function compute_plot_tailstats(
        qoisnaps::Vector{NFr}
        ;
        dtofds::Function,
        blocksizes::Vector{Int64},
        tailstatsfile::String,
        figfile::String,
        title::String,
        qoilabel::String,
        recompute::Bool=true,
        replot::Bool=true,
        pause::Bool=false,
    ) where NFr<:Real
    if recompute
        qoitailstats = Vector{NamedTuple}()
        rng = Random.MersenneTwister(2958)
        for blocksize = blocksizes
            try
                tasts = estimate_tailstats_evt(qoisnaps, blocksize)
                if pause
                    @infiltrate
                end
                push!(qoitailstats, (; blocksize, tasts...))
            catch err
                println("block size $(blocksize) no good")
            end
        end
        jldopen(tailstatsfile,"w") do f; f["qoitailstats"] = qoitailstats; end
    else
        qoitailstats = jldopen(tailstatsfile,"r") do f; f["qoitailstats"]; end
    end
    (;
     tast_all_emp,
     tast_bmx_emp,
     tast_bmx_gev,
     gevpar,
     tast_pot_emp,
     tast_pot_gpd,
     gpdpar,
    ) = Resemble.unzipnt(qoitailstats) 
    blocksizes = [qts.blocksize for qts=qoitailstats]
    blocksizeticks = (dtofds.(blocksizes), map(b->@sprintf("%d", dtofds(b)), blocksizes))
    if replot
        thmax = theme_ax(labelinflation=1.2)
        evtparsymbs = ["μ","σ","ξ"]
        fig = Figure(size=(500,400))
        lout = fig[1,1] = GridLayout()
        lab = Label(lout[1,1:2], qoilabel; theme_label()...)
        ax_gev = Axis(lout[2:4,1]; thmax..., title=title, xscale=log10, xlabel="Return period", xlabelvisible=false, xticklabelsvisible=false, titlevisible=false, ylabel="GEV", ylabelrotation=0)
        ax_gpd = Axis(lout[5:7,1]; thmax..., title=title, xscale=log10, xlabel="Return period", xlabelvisible=false, xticklabelsvisible=true, titlevisible=false, ylabel="GPD", ylabelrotation=0)
        axs_gevpar = [Axis(lout[1+i,2]; thmax..., xlabel="block size", xlabelvisible=false, xticklabelsvisible=false, xticks=blocksizeticks, ylabel=evtparsymbs[i], ylabelrotation=0, xscale=log10, title="GEV", titlevisible=false, yticks=LinearTicks(3)) for i=1:3]
        axs_gpdpar = [Axis(lout[4+i,2]; thmax..., xlabel="block size", xlabelvisible=(i==3), xticklabelsvisible=(i==3), xticks=blocksizeticks, ylabel=evtparsymbs[i], ylabelrotation=0, xscale=log10, title="GPD", titlevisible=false, yticks=LinearTicks(3)) for i=1:3]
        for (ax,tast_emp,tast_evt,evtpar,axs_evtpar) = (
                                             (ax_gev,tast_bmx_emp,tast_bmx_gev,gevpar,axs_gevpar),
                                             (ax_gpd,tast_pot_emp,tast_pot_gpd,gpdpar,axs_gpdpar)
                                            )
            retper_max = 0
            for (ibl,blocksize) in enumerate(blocksizes)
                colargs = (; color=ibl, colormap=:managua, colorrange=length(blocksizes).*(0,1))  
                idx_all_emp,idx_emp,idx_evt = [findall(isfinite.(tast.retpers)) for tast=[tast_all_emp[ibl],tast_emp[ibl],tast_evt[ibl]]]
                scatter!(ax, dtofds.(round.(Int64,tast_emp[ibl].retpers[idx_emp])), tast_emp[ibl].ccdfcond.levels[idx_emp]; marker=:star6, markersize=5+1.5*(length(blocksizes)-ibl), colargs...)
                label_pref = @sprintf("%.1E", dtofds.(round.(Int64,tast_evt[ibl].retpers[1])))
                try
                    lines!(ax, dtofds.(tast_evt[ibl].retpers[idx_evt]), tast_evt[ibl].ccdfcond.levels[idx_evt]; color=ibl, colargs..., label=@sprintf("%s, %s",label_pref, slug(evtpar[ibl])))
                catch err
                    @infiltrate
                    error()
                end
                #hlines!(ax, tast_evt[ibl].ccdfcond.levels[1]; colargs...)
                @infiltrate any(<(tast_evt[ibl].ccdfcond.levels[1]), tast_evt[ibl].ccdfcond.levels[idx_evt])
                retper_max = max(retper_max, maximum(filter(isfinite,tast_emp[ibl].retpers)))
                for (ipar,par) in enumerate(fieldnames(typeof(evtpar[ibl])))
                    scatter!(axs_evtpar[ipar], dtofds(blocksize), getfield(evtpar[ibl], par); color=ibl, colargs...)
                end
                # TODO see if this works 
            end
            xlims!(ax, dtofds.([blocksizes[1],32*retper_max]))
        end
        thmleg = theme_legend()
        rowsize!(lout, 1, Relative(1/6))
        colsize!(lout, 1, Relative(1/2))
        hlines!(axs_gevpar[3], 0; color=:black, linestyle=(:dash,:dense))
        hlines!(axs_gpdpar[3], 0; color=:black, linestyle=(:dash,:dense))
        for i=1:3; linkyaxes!(axs_gevpar[i], axs_gpdpar[i]); end
        rowgap!.(Ref(lout),[1,2,3,5,6],0)
        rowgap!(lout, 4, 15)
        colgap!(lout,1,10)
        colsize!(lout, 1, Relative(3/5))
        ax_gpd.xlabelvisible = true
        linkaxes!(ax_gev,ax_gpd)
        save(figfile, fig)
    end
end

