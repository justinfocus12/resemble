include("./ModAlg.jl")

Base.@kwdef struct DirectSimulationParams{NFr<:Real} <: AbstractAlgoParams
    sime_root::Int64  # sime for "snapshot time": (physical time) / (snapshot interval)
    Nsnap_chunk::Ref{Int64} # 
    Nchunk::Ref{Int64} # we might want to extend the number of whorls / trunk segments 
end
function slug(alpm::DirectSimulationParams)
    s = @sprintf("DirectSimulation")
    return s
end

struct DirectSimulationScorecard{NFr} <: AbstractScorecard{NFr}
    Rs::Vector{Vector{NFr}} # observables of time ("intensity", e.g., Rain); some kind of "reduction" of the full state vector. Each column is a different observable, and each row is a different timestamp.

    function DirectSimulationScorecard(NFr::Type{<:Real})
        Rs = Vector{Matrix{NFr}}([])
        return new{NFr}(Rs)
    end
end


function initialize_ensemble(fdic_root::AbstractMemberFDIC, alpm::DirectSimulationParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    ense = Ensemble()
    scrd = DirectSimulationScorecard(NFr)
    evolve_algo_state!(ense, scrd, fdic_root, alpm.sime_root, alpm.Nsnap_trunk, nothing, alpm, phpm)
    return ense, scrd
end


function extend_ensemble!(ense::Ensemble, scrd::DirectSimulationScorecard{NFr}, alpm::DirectSimulationParams{NFr}, phpm::AbstractPhysicsParams{NFr}, trajdir::String) where NFr<:Real
    Nmemb = enssize(ense)
    @assert Nmemb>0
    parent = Nmemb
    parentEM = ense.memlist[parent]
    sime_init = parentEM.sime_init + parentEM.Nsnap - 1
    fdic = build_fdic_from_parent(parentEM.fdic, alpm.Nsnap_branch[], Nmemb, alpm, phpm, trajdir)
    evolve_algo_state!(ense, scrd, fdic, sime_init, alpm.Nsnap_branch, parent, alpm, phpm)
end

function evolve_algo_state!(ense::Ensemble, scrd::DirectSimulationScorecard{NFr}, fdic::AbstractMemberFDIC, sime_init::Int64, Nsnap::Int64, parent::Ornt{Int64}, alpm::DirectSimulationParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    # ---------- the main computation happens here ---------
    Rsnaps,S = integrate_and_observe(phpm, fdic) 
    # ------------------------------------------------------
    push!(scrd.Rs, Rsnaps)
    add_member!(ense, EnsembleMember(fdic, sime_init, Nsnap); parent=parent)
end

function build_fdic_from_parent(fdic_anc::TBHDirectSimulationFDIC{NFr}, Nsnap::Int64, Nmemb::Int64, pert::NFr, alpm::DirectSimulationParams{NFr}, phpm::TBHParams{NFr}, trajdir::String) where NFr<:Real
    return error("must implement build_fdic_from_parent")
end

function severity_from_intensity(R::Vector{NFr}) where NFr<:Real
    # if this depends on additional parameters of the specific application, capture those dependencies from the local scope 
    return error("must implement severity function")
end
# ----------- Post-analysis methods --------------

function estimate_return_periods(ense::Ensemble, scrd::DirectSimulationScorecard{NFr}, alpm::DirectSimulationParams{NFr}, block_length::Int64) where NFr<:Real
    Nmemb = enssize(ense)
    Rsnaps = vcat(scrd.Rs[1][1], reduce(vcat, map(Rs->Rs[2:end], scrd.Rs)))
    ssnaps = ense.memlist[1].sime_init .+ (0:length(Rsnaps))

    Nblocks = div(length(Rsnaps), block_length)
    block_maxima = maximum(reshape(Rsnaps, (block_length,Nblocks)); dims=1)[1,:]
    levels,probs = empirical_ccdf(block_maxima)
    periods = return_period_from_exceedance_probability.(probs, Ref(block_length))
    return levels,probs,periods
end

function plot_return_curve(ense::Ensemble, scrd::DirectSimulationScorecard{NFr}, alpm::DirectSimulationParams{NFr}
        ;
        plotdir::String, 
        dtsnap::Rational{Int64}, 
        block_length::Int64,
    ) where NFr<:Real
    rlevs,probs,rpers = estimate_return_periods(ense, scrd, alpm, block_length)
    thmax = theme_ax()
    fig = Figure(size=(200,200))
    lout = fig[1,1] = GridLayout()
    ax = Axis(lout[1,1]; thmax..., xlabel="Return period", ylabel="Return level", xscale=log10)
    scatterlines!(ax, rpers.*dtsnap, rlevs; marker=:circle, markersize=5, color=:black)
    save(joinpath(plotdir,"return_curves.png"), fig)
end



function plot_spaghettus(ense::Ensemble, scrd::DirectSimulationScorecard{NFr}, alpm::DirectSimulationParams{NFr}
        ;
        t_init::Rational{Int64},
        dtsnap::Rational{Int64},
        plotdir::String,
    ) where NFr<:Real
    # TODO
    thmax = theme_ax()
    Rlims = reduce((EE,VV)->(min(EE[1],minimum(VV)),max(EE[2],maximum(VV))), scrd.Rs; init=(Inf,-Inf))
    Rsnaps = vcat(scrd.Rs[1][1], reduce(vcat, map(Rs->Rs[2:end], scrd.Rs)))
    ssnaps = ense.memlist[1].sime_init .+ (0:length(Rsnaps))

    fig = Figure(size=(500,200)
    lout = fig[1,1] = GridLayout()
    Rsnaps = vec(reduce(hcat, scrd.Rs)[2:end,:])
    tsnaps 
    t0 = tsnaps1[1]
    tsnaps1 .-= t0

    ax1 = Axis(lout[1,1]; thmax..., xlabel=@sprintf("𝑡−%.1f",t0), ylabel="𝑅(𝑡)=\n(½)𝑢(π,𝑡)²", ylabelrotation=0, xlabelvisible=false, xticklabelsvisible=false, limits=((tsnaps1[1],tsnaps1[end]), Rlims))
    ax2 = Axis(lout[2,1]; thmax..., xlabel=@sprintf("𝑡−%.1f",t0), ylabel="δ𝑆=\nδ[maxₜ𝑅(𝑡)]", ylabelrotation=0, xlabelvisible=true, limits=((tsnaps1[1],tsnaps1[end]), DSlims))
    tidx_resp = vcat(
                     argmax(scrd.Rs[born_rule(whmembs)]),
                     range(1, length(tsnaps1); length=Ntresp+2)[2:end-1] .|> round .|> Int64
                    ) |> unique |> sort 
    for i_memb = reverse(1:length(whmembs))
        memb = whmembs[i_memb]
        ssnaps,tsnaps = snaps_of_member(ense.memlist[memb])
        tsnaps .-= t0
        lineargs = (; color=(memb==whmembs[1] ? :black : :grey79))
        lines!(ax1, tsnaps, scrd.Rs[memb]; lineargs...)
        scatargs = (; color=scrd.perts[memb], colormap=:coolwarm, colorrange=(alpm.pert_scale/2).*(-1,1), marker=(memb==whmembs[1] ? :xcross : :circle), markersize=10)
        scatter!(ax2, tsnaps[argmax(scrd.Rs[memb])], DSs[i_memb,whorl]; alpha=0.5, scatargs...)
        #lines!(ax2, tsnaps, ((sibrank-1)/Nsib).*(1:length(tsnaps)); color=color)
    end
    hlines!(ax1, scrd.Ss[born_rule(whmembs)]; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
    hlines!(ax2, 0; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
    for (iresp,itresp) in enumerate(tidx_resp)
        DRlims = DRabslim[itresp].*(-1,1)
        vlines!.((ax1,ax2), tsnaps1[itresp]; color=:deepskyblue, linewidth=0.5, linestyle=(:dash,:dense))
        ax3 = Axis(lout[2+iresp,1]; 
                   thmax..., 
                   xlabel="δω", xlabelvisible=false, xticklabelsvisible=false, 
                   ylabel=@sprintf("δ𝑅(𝑡₀+%.1f)",tsnaps1[itresp]), ylabelrotation=0, 
                   limits=((alpm.pert_scale/2).*(-1,1), DRlims)
                  )
        scatter!(ax3, scrd.perts[whmembs], DRs[itresp,:,whorl]; color=scrd.perts[whmembs], colormap=:coolwarm, colorrange=(alpm.pert_scale/2).*(-1,1), marker=:circle) 
        for (i_memb,memb) in enumerate(whmembs)
            lines!(ax3, scrd.perts[memb].+dphases, DRs[itresp,i_memb,whorl].+scrd.dRs[memb][itresp].*dphases; color=:black, linewidth=0.75)
        end
        hlines!(ax3, 0; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
        vlines!(ax3, 0; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
    end
    vlines!.((ax1,ax2), tsnaps1[argmax(scrd.Rs[born_rule(whmembs)])]; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
    ax4 = Axis(lout[2+(Ntresp+1)+1,1]; 
               thmax..., 
               xlabel="δω", xlabelvisible=true, xticklabelsvisible=true, 
               ylabel=@sprintf("δS"), ylabelrotation=0, 
               limits=((alpm.pert_scale/2).*(-1,1), DSlims)
              )
    scatter!(ax4, scrd.perts[whmembs], DSs[:,whorl]; color=scrd.perts[whmembs], colormap=:coolwarm, colorrange=(alpm.pert_scale/2).*(-1,1), marker=:circle) 
    for (i_memb,memb) in enumerate(whmembs)
        lines!(ax4, scrd.perts[memb].+dphases, DSs[i_memb,whorl].+scrd.dSs[memb].*dphases; color=:black, linewidth=0.75)
    end
    hlines!(ax4, 0; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
    vlines!(ax4, 0; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
    rowgap!(lout, 1, 0)
    rowgap!(lout, 2, 20)
    for row = 3:(1+Ntresp+1)
        rowgap!(lout, row, 0)
    end
    rowgap!(lout, 2+Ntresp+1, 20)

    nrows = 2+(Ntresp+1)+1
    rowsize!(lout, 1, Relative(150/figheight))
    rowsize!(lout, 2, Relative(100/figheight))
    rowsize!(lout, nrows, Relative(100/figheight))

    save(joinpath(plotdir,"spaghetti_response_whorl$(whorl).png"), fig)
end

