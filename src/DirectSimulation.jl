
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


function vcatclip(R1::Vector{NF}, R2::Vector{NF}) where NF<:Number
    if R1[end] != R2[1]
        error("Endpoints don't match: $(R1[end])!=$(R2[1])")
    end
    return vcat(R1, R2[2:end])
end

function catclip(U1::Array{NF,ndim}, U2::Array{NF,ndim}; dim::Ornt{Int64}=nothing) where {NF<:Number, ndim}
    dim = something(dim,ndims(U1))
    return cat(U1, selectdim(U2, dim, 2:size(U2,dim)); dims=dim)
end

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
        qoinames::NTuple{Nqoi,Symbol},
        ense::Ensemble,
        scrd::DirectSimulationScorecard{NFr},
        ;
        dtofds::Function,
        bodystatsfile::String,
        figfile::String,
        qoigrouplabel::String,
        qoilabels::NTuple{Nqoi,String},
        title=nothing,
        recompute::Bool=true,
        replot::Bool=true,
    ) where {NFr<:Real,Nqoi}
    if recompute
        qois = load_qois(ense, scrd; qoinames)
        ccdfs = Resemble.mapnt(qoi->Resemble.CCDF_empirical(qoi,32), qois)
        pdfs = Resemble.mapnt(Resemble.pdf_from_ccdf, ccdfs)
        jldopen(bodystatsfile,"w") do ff
            ff["ccdfs"] = ccdfs
            ff["pdfs"] = pdfs
        end
    end
    if replot
        ccdfs,pdfs = jldopen(bodystatsfile,"r") do ff; ff["ccdfs"],ff["pdfs"]; end
        midlevels(levs) = (levs[1:end-1].+levs[2:end])./2
        # Layout: PDF on top, CCDF on bottom
        thmax = theme_ax()
        thmleg = theme_legend()
        fig = Figure(size=(400,300))
        lout = fig[1,1] = GridLayout()
        axpdf = Axis(lout[1,1]; thmax..., yscale=identity, title=title, xlabel=qoigrouplabel, xlabelvisible=false, ylabel="PDF")
        axccdf = Axis(lout[2,1]; thmax..., yscale=log10, title, titlevisible=false, xlabel=qoigrouplabel, ylabel="CCDF")
        maxspdf = zeros(NFr,length(qoinames))
        minpdf = NFr(Inf)
        minccdf = NFr(Inf)
        for (i_qoiname,qoiname) in enumerate(qoinames)
            colargs = (; color=i_qoiname,colormap=:managua,colorrange=length(qoinames).*(0,1))
            lines!(axpdf, midlevels(ccdfs[qoiname].levels), pdfs[qoiname]; colargs..., label=qoilabels[i_qoiname])
            lines!(axccdf, ccdfs[qoiname].levels, ccdfs[qoiname].excprobs; colargs..., label=qoilabels[i_qoiname])
            minpdf = min(minpdf,minimum(filter(>(0), pdfs[qoiname])))
            maxspdf[i_qoiname] = maximum(pdfs[qoiname])
            minccdf = min(minccdf,minimum(filter(>(0), ccdfs[qoiname].excprobs)))
        end
        ylims!(axpdf, 0, min(maximum(maxspdf), 3*minimum(maxspdf)))
        ylims!(axccdf, minccdf, 1)
        leg = Legend(lout[1,2], axpdf, qoigrouplabel; thmleg...)
        colsize!(lout,1,Relative(2/3))
        colgap!(lout,1,0)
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
        title::String="",
        recompute::Bool=true,
        replot::Bool=true,
    ) where NFr<:Real
    if recompute
        qoitailstats = Vector{NamedTuple}()
        rng = Random.MersenneTwister(2958)
        for blocksize = blocksizes
            threshold_cquantile = -NFr(expm1(-9/blocksize))
            @show threshold_cquantile
            tasts = estimate_tailstats_evt(qoisnaps, blocksize, threshold_cquantile)
            push!(qoitailstats, (; blocksize, tasts...))
        end
        jldopen(tailstatsfile,"w") do f; f["qoitailstats"] = qoitailstats; end
    else
        qoitailstats = jldopen(statsfile,"r") do f; f["qoitailstats"]; end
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
    if replot
        thmax = theme_ax()
        fig = Figure(size=(750,500))
        lout = fig[1,1] = GridLayout()
        ax_gev,ax_gpd = [Axis(lout[i,1]; thmax..., ylabel="Return level", title=title, xscale=log10, xlabel="Return period", xlabelvisible=false, xticklabelsvisible=false, ) for i=1:2]
        for (ax,tast_emp,tast_evt,evtpar) = (
                                             (ax_gev,tast_bmx_emp,tast_bmx_gev,gevpar),
                                             (ax_gpd,tast_pot_emp,tast_pot_gpd,gpdpar)
                                            )
            for (ibl,blocksize) in enumerate(blocksizes)
                colargs = (; color=ibl, colormap=:managua, colorrange=length(blocksizes).*(0,1))  
                idx_all_emp,idx_emp,idx_evt = [findall(isfinite.(tast.retpers)) for tast=[tast_all_emp[ibl],tast_emp[ibl],tast_evt[ibl]]]
                scatter!(ax, dtofds.(round.(Int64,tast_emp[ibl].retpers[idx_emp])), tast_emp[ibl].ccdfcond.levels[idx_emp]; marker=:star6, markersize=5+1.5*(length(blocksizes)-ibl), colargs...)
                label_pref = @sprintf("%.1E", dtofds.(round.(Int64,tast_evt[ibl].retpers[1])))
                lines!(ax, dtofds.(round.(Int64,tast_evt[ibl].retpers[idx_evt])), tast_evt[ibl].ccdfcond.levels[idx_evt]; color=ibl, colargs..., label=@sprintf("%s, %s",label_pref, slug(evtpar[ibl])))
                hlines!(ax, tast_evt[ibl].ccdfcond.levels[1]; colargs...)
                @infiltrate any(<(tast_evt[ibl].ccdfcond.levels[1]), tast_evt[ibl].ccdfcond.levels[idx_evt])
            end
        end
        thmleg = theme_legend()
        leg_gev = Legend(lout[1,2], ax_gev, "block size, GEV(μ,σ,ξ)"; thmleg..., framevisible=true)
        leg_gpd = Legend(lout[2,2], ax_gpd, "μ-return period, GPD(μ,σ,ξ)"; thmleg..., framevisible=true)
        colsize!(lout, 1, Relative(3/5))
        rowgap!(lout,1,0)
        colgap!(lout,1,0)
        ax_gpd.xlabelvisible = ax_gpd.xticklabelsvisible = true
        ax_gpd.titlevisible = false
        linkaxes!(ax_gev,ax_gpd)
        save(figfile, fig)
    end
end

