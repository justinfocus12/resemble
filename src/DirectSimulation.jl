function build_fdic_from_parent(ense, scrd, phpm, alpm) end

Base.@kwdef struct DirectSimulationParams{NFr<:Real} <: AbstractAlgoParams
    sime_root::Int64  # sime for "snapshot time": (physical time) / (snapshot interval)
    duration_chunk::Ref{Int64} # 
    Nchunk::Ref{Int64} # we might want to extend the number of whorls / trunk segments 
    qoinames::NTuple{Nqoi,Symbol} where Nqoi
end
function slug(alpm::DirectSimulationParams)
    s = @sprintf("DirectSimulation")
    return s
end

Base.@kwdef struct DirectSimulationScorecard{NFr<:Real} <: AbstractScorecard{NFr}
    qois::NamedTuple{qoinames,NTuple{Nqoi,Vector{Vector{NFr}}}} where {qoinames,Nqoi} # (quantity of interest, ensemble member, sime)

end
function DirectSimulationScorecard(alpm::DirectSimulationParams{NFr}) where NFr<:Real
    qois = (; (qn=>Vector{Vector{NFr}}([]) for qn=alpm.qoinames)...)
    return DirectSimulationScorecard{NFr}(qois=qois)
end

function initialize_ensemble(fdic_root::AbstractMemberFDIC, alpm::DirectSimulationParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    ense = Ensemble()
    scrd = DirectSimulationScorecard(alpm)
    evolve_algo_state!(ense, scrd, fdic_root, alpm, phpm; parentmemb=nothing)
    return ense, scrd
end


function extend_ensemble!(ense::Ensemble, scrd::DirectSimulationScorecard{NFr}, alpm::DirectSimulationParams{NFr}, phpm::AbstractPhysicsParams{NFr}, trajdir::String) where NFr<:Real
    Nmemb = Resemble.enssize(ense)
    @assert Nmemb>0
    parentmemb = Nmemb
    fdic_parent = ense.memlist[parentmemb].fdic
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
    add_member!(ense, EnsembleMember(fdic, get_sime_init(fdic), get_duration(fdic)); parentmemb)
end

# ----------- Post-analysis methods --------------


function compute_plot_return_curves(
        qoisnaps::Vector{NFr}
        ;
        dtsnap::Rational{Int64}, 
        blocksizes::Vector{Int64},
        statsfile::String,
        figfile::String,
        title::String="",
        recompute::Bool=true,
        replot::Bool=true,
    ) where NFr<:Real
    if recompute
        qoistats = Vector{NamedTuple}()
        for blocksize = blocksizes
            tasts = estimate_probability_evt(qoisnaps, blocksize)
            push!(qoistats, (; blocksize, tasts...))
        end
        jldopen(statsfile,"w") do f; f["qoistats"] = qoistats; end
    else
        qoistats = jldopen(statsfile,"r") do f; f["qoistats"]; end
    end
    (;
     tast_all_emp,
     tast_bmx_emp,
     tast_bmx_gev,
     gevpar,
     tast_pot_emp,
     tast_pot_gpd,
     gpdpar,
    ) = Resemble.unzipnt(qoistats) 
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
                colargs = (; color=ibl, colormap=:hawaii, colorrange=(1,length(blocksizes)))  
                idx_all_emp,idx_emp,idx_evt = [findall(isfinite.(tast.retpers)) for tast=[tast_all_emp[ibl],tast_emp[ibl],tast_evt[ibl]]]
                #if ibl==1; scatterlines!(ax, tast_all_emp[ibl].retpers[idx_all_emp].*dtsnap, tast_all_emp[ibl].ccdfcond.levels[idx_all_emp]; marker=:circle, markersize=10, color=:grey79); end
                scatter!(ax, tast_emp[ibl].retpers[idx_emp].*dtsnap, tast_emp[ibl].ccdfcond.levels[idx_emp]; marker=:star6, markersize=5+1.5*(length(blocksizes)-ibl), colargs...)
                label_pref = @sprintf("%.1E", dtsnap*tast_evt[ibl].retpers[1])
                lines!(ax, tast_evt[ibl].retpers[idx_evt].*dtsnap, tast_evt[ibl].ccdfcond.levels[idx_evt]; color=ibl, colargs..., label=@sprintf("%s, %s",label_pref, slug(evtpar[ibl])))
                hlines!(ax, tast_evt[ibl].ccdfcond.levels[1]; colargs...)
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

function vcatclip(R1::Vector{NF}, R2::Vector{NF}) where NF<:Number
    if R1[end] != R2[1]
        error("Endpoints don't match: $(R1[end])!=$(R2[1])")
    end
    return vcat(R1, R2[2:end])
end

function catclip(U1::Array{NF,ndim}, U2::Array{NF,ndim}; dim::Ornt{Int64}=nothing) where {NF<:Number, ndim}
    if isnothing(dim); dim=ndim; end
    return cat(U1, selectdim(U2, dim, 2:size(U2,dim)); dims=dim)
end

function load_sime(ense::Ensemble, scrd::DirectSimulationScorecard{NFr}) where NFr<:Real
    return collect(range(
                         get_sime_init(ense.memlist[1].fdic), 
                         get_sime_init(ense.memlist[end].fdic)+get_duration(ense.memlist[end].fdic); 
                         step=1)
                  )
end

function load_qoi(ense::Ensemble, scrd::DirectSimulationScorecard{NFr}, qoiname::Symbol) where NFr<:Real
    return reduce(vcatclip, scrd.qois[qoiname])
end
function load_qois(ense::Ensemble, scrd::DirectSimulationScorecard{NFr}) where NFr<:Real
    return (; (qoiname=>load_qoi(ense,scrd,qoiname) for qoiname=keys(scrd.qois))...)
end

function load_qoi_adhoc_scalar(ense::Ensemble; load_observable_fun::Function,)
    obsmemb(memb) = load_observable_fun(ense.memlist[memb].fdic)
    return reduce(vcatclip, obsmemb.(1:enssize(ense)))
end

function load_qoi_adhoc_tensor(ense::Ensemble; load_observable_fun::Function, dim=nothing)
    obsmemb(memb) = load_observable_fun(ense.memlist[memb].fdic)
    catfun = (q1,q2) -> catclip(q1, q2; dim)
    return reduce(catfun, obsmemb.(1:enssize(ense)))
end


function plot_spaghettus(ense::Ensemble, scrd::DirectSimulationScorecard{NFr}, alpm::DirectSimulationParams{NFr}
        ;
        load_observable_fun::Ornt{Function}=nothing,
        t_init::Rational{Int64},
        dtsnap::Rational{Int64},
        plotdir::String,
        Rlabel::Ornt{String}=nothing,
        title::Ornt{String}=nothing,
        tmin_plot::Ornt{Rational{Int64}}=nothing,
        tmax_plot::Ornt{Rational{Int64}}=nothing,
        figfile_suffix::String="",
        obsscale=identity,
        obslo::Ornt{NFr}=nothing,
        obshi::Ornt{NFr}=nothing,
        obspad::NFr=zero(NFr),
    ) where NFr<:Real
    Nmemb = enssize(ense)
    thmax = theme_ax()
    Rsnaps = let
        if isnothing(load_observable_fun)
            vcat(scrd.Rs[1][1], reduce(vcat, map(Rs->Rs[2:end], scrd.Rs)))
        else
            Rsnaps = zeros(NFr, ense.memlist[Nmemb].sime_init + ense.memlist[Nmemb].Nsnap - ense.memlist[1].sime_init)
            it = 0
            for memb = 1:Nmemb
                Rs_memb = load_observable_fun(ense.memlist[memb].fdic)
                if memb > 1
                    if !(Rs_memb[1] == Rsnaps[it+1])
                        @infiltrate
                        error()
                    end
                end
                Rsnaps[it+1:it+ense.memlist[memb].Nsnap] .= Rs_memb
                it += ense.memlist[memb].Nsnap - 1
            end
            Rsnaps
        end
    end
    #tsnaps = vcat(t_init, reduce(vcat, map(memb->snaps_of_member(ense.memlist[memb][2][2:end], 1:Nmemb))))
    tsnaps = t_init .+ dtsnap.*(0:length(Rsnaps)-1)
    if isnothing(tmin_plot); tmin_plot=t_init; end
    if isnothing(tmax_plot); tmax_plot=tsnaps[end]; end
    if isnothing(obslo); obslo=minimum(Rsnaps); end
    if isnothing(obshi); obshi=maximum(Rsnaps); end
    obslo,obshi = Resemble.padbounds(obslo,obshi,max(obspad, (obshi/20)))
    
    # PDFs, both long- and short-term
    Rlims = (obslo,obshi)
    bin_edges = collect(range(Rlims...; length=33))
    bin_centers = (bin_edges[2:end] .+ bin_edges[1:end-1])./2
    Rccdf = mean(Rsnaps .> bin_edges'; dims=1)[1,:]
    Rpdf = -diff(Rccdf)./diff(bin_edges)

    fig = Figure(size=(700,200))
    lout = fig[1,1] = GridLayout()

    ax1 = Axis(lout[1,1]; thmax..., xlabel=@sprintf("𝑡"), ylabel=@sprintf("𝑅(𝑡)%s", (isnothing(Rlabel) ? "" : " =\n"*Rlabel)),  title=title, ylabelrotation=0, xlabelvisible=true, xticklabelsvisible=true, limits=((tmin_plot,tmax_plot), Rlims), yscale=obsscale)
    lineargs = (; color=:black, linewidth=1, linestyle=:solid)
    lines!(ax1, tsnaps, Rsnaps; lineargs...)

    Rpdflims = extrema(filter(>(0),Rpdf))
    ax2 = Axis(lout[1,2]; thmax..., xlabel="ℙ{𝑅∈𝑟±(½)𝑑𝑟}/𝑑𝑟", ylabel="𝑟", title="PDF", yticklabelsvisible=false, limits=(Rpdflims, Rlims), xscale=log10, yscale=obsscale)
    lines!(ax2, max.(vcat(Rpdflims[1]/2, vec(hcat(Rpdf, Rpdf)'), Rpdflims[1]/2), Rpdflims[1]+eps(NFr)), vec(hcat(bin_edges, bin_edges)'), color=:black)
    ax3 = Axis(lout[1,3]; thmax..., xlabel="ℙ{𝑅>𝑟}", title="CCDF", yticklabelsvisible=false, limits=((minimum(filter(>(0),Rccdf)),1), Rlims), xscale=log10, yscale=obsscale)
    scatterlines!(ax3, Rccdf, bin_edges; color=:black)

    colsize!(lout, 1, Relative(2/3))
    colgap!(lout, 1, 20)
    colgap!(lout, 2, 0)
    save(joinpath(plotdir,@sprintf("spaghettus%s.png", figfile_suffix)), fig)
end

