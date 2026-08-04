include("./ModAlg.jl")
import Enzyme as Enz

Base.@kwdef struct PeriodicBranchParams{NFr<:Real} <: AbstractAlgoParams
    pert_scale::NFr # Same scale factor applied to different components of a multivariable perturbations 
    sime_root::Int64  # sime for "snapshot time": (physical time) / (snapshot interval)
    Nsnap_trunk::Int64
    Nsnap_branch::Int64
    Nbranch::Ref{Int64} # we might want to extend the number of branches 
    Nwhorl::Ref{Int64} # we might want to extend the number of whorls / trunk segments 
end
function fullsize(alpm::PeriodicBranchParams)
    return 1 + alpm.Nwhorl[] * alpm.Nbranch[]
end
function slug(alpm::PeriodicBranchParams)
    s = @sprintf("PeriodicBranch_psc%.0E", alpm.pert_scale)
    return s
end

struct PeriodicBranchScorecard{NFr} <: AbstractScorecard{NFr}
    perts::Vector{NFr} # scalar perturbations (will also go into forming the FDICs)
    Rs::Vector{Vector{NFr}} # observables of time ("intensity", e.g., Rain); some kind of "reduction" of the full state vector. Each column is a different observable, and each row is a different timestamp.
    dRs::Vector{Vector{NFr}} # Derivatives
    Ss::Vector{NFr} # scalar scores that are computable from (multivariate) R(t)s alone ("severity", e.g., "storm")
    dSs::Vector{NFr} # predicted derivatives 

    function PeriodicBranchScorecard(NFr::Type{<:Real})
        perts = Vector{Vector{NFr}}([])
        Rs = Vector{Matrix{NFr}}([])
        dRs = Vector{Matrix{NFr}}([])
        Ss = Vector{NFr}([])
        dSs = Vector{NFr}([])
        return new{NFr}(perts, Rs, dRs, Ss, dSs)
    end
end

function which_branch_to_extend(ense::Ensemble, scrd::PeriodicBranchScorecard{NFr}, alpm::PeriodicBranchParams{NFr}) where NFr<:Real
    # The particular algorithm can of course override this rule
    born_rule = first
    Nwhorl = num_whorls(ense.famtree; born_rule=born_rule)
    if Nwhorl < alpm.Nwhorl[]
        whorl = Nwhorl + 1 # which whorl to grow from 
    else
        widths = whorl_widths(ense.famtree; born_rule=born_rule)
        whorl = findfirst(<(alpm.Nbranch[]), widths)
    end
    parent = reduce((anc,_)->born_rule(Graphs.outneighbors(ense.famtree, anc)), 1:whorl-1; init=1)
    return parent
end


function assemble_responses(ense::Ensemble, scrd::PeriodicBranchScorecard{NFr}, alpm::PeriodicBranchParams{NFr}; born_rule=first) where NFr<:Real
    # subtract the ancestor's response
    born_rule = first
    Nwhorl = num_whorls(ense.famtree; born_rule)
    Nmemb = enssize(ense)
    DRs = NaN.*ones(NFr, (alpm.Nsnap_branch, alpm.Nbranch[], Nwhorl)) # first column is nans
    DSs = NaN.*ones(NFr, (alpm.Nbranch[], Nwhorl))
    for whorl = 1:Nwhorl
        whmembs = whorl_members(ense.famtree, whorl; born_rule)
        who = born_rule(whmembs)
        for (i_memb,memb) in enumerate(whmembs)
            DRs[:,i_memb,whorl] .= scrd.Rs[memb] .- scrd.Rs[who]
            DSs[i_memb,whorl] = scrd.Ss[memb] - scrd.Ss[who]
        end
    end
    return DRs,DSs
end

function initialize_ensemble(fdic_root::AbstractMemberFDIC, alpm::PeriodicBranchParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    ense = Ensemble()
    scrd = PeriodicBranchScorecard(NFr)
    update_algo_state!(ense, scrd, fdic_root, alpm.sime_root, alpm.Nsnap_trunk, nothing, alpm, phpm)
    return ense, scrd
end


function extend_ensemble!(ense::Ensemble, scrd::PeriodicBranchScorecard{NFr}, alpm::PeriodicBranchParams{NFr}, phpm::AbstractPhysicsParams{NFr}, trajdir::String) where NFr<:Real
    Nmemb = enssize(ense)
    @assert Nmemb>0
    parent = which_branch_to_extend(ense, scrd, alpm)
    parentEM = ense.memlist[parent]
    sime_init = parentEM.sime_init + parentEM.Nsnap - 1
    branch = length(Graphs.outneighbors(ense.famtree, parent)) 
    pert = alpm.pert_scale * NFr(van_der_corput(branch+1) - 1//2)
    fdic = build_fdic_from_parent(parentEM.fdic, alpm.Nsnap_branch, Nmemb, pert, alpm, phpm, trajdir)
    update_algo_state!(ense, scrd, fdic, sime_init, alpm.Nsnap_branch, parent, alpm, phpm)
end

function update_algo_state!(ense::Ensemble, scrd::PeriodicBranchScorecard{NFr}, fdic::AbstractMemberFDIC, sime_init::Int64, Nsnap::Int64, parent::Ornt{Int64}, alpm::PeriodicBranchParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    # ---------- the main computation happens here ---------
    dRsnaps,Rsnaps,dS,S = integrate_and_observe(phpm, fdic) 
    # ------------------------------------------------------
    push!(scrd.perts, fdic.pert)
    push!(scrd.Rs, Rsnaps)
    push!(scrd.dRs, dRsnaps)
    push!(scrd.Ss, S)
    push!(scrd.dSs, dS)
    add_member!(ense, EnsembleMember(fdic, sime_init, Nsnap); parent=parent)
end

function build_fdic_from_parent(fdic_anc::TBHPeriodicBranchFDIC{NFr}, Nsnap::Int64, Nmemb::Int64, pert::NFr, alpm::PeriodicBranchParams{NFr}, phpm::TBHParams{NFr}, trajdir::String) where NFr<:Real
    return error("must implement build_fdic_from_parent")
end

function severity_from_intensity(R::Vector{NFr}) where NFr<:Real
    # if this depends on additional parameters of the specific application, capture those dependencies from the local scope 
    return error("must implement severity function")
end
# ----------- Post-analysis methods --------------
function plot_spaghetti(ense::Ensemble, scrd::PeriodicBranchScorecard{NFr}, alpm::PeriodicBranchParams{NFr}
        ;
        plotdir::String,
        whorl::Int64,
        Ntresp=3, # how many response times to plot 
        born_rule=first,
    ) where NFr<:Real
    # TODO
    thmax = theme_ax()
    Nwhorl = num_whorls(ense.famtree)
    dphases = alpm.pert_scale/alpm.Nbranch[].* [-1,1]
    Rlims = reduce((EE,VV)->(min(EE[1],minimum(VV)),max(EE[2],maximum(VV))), scrd.Rs; init=(Inf,-Inf))
    Slims = extrema(scrd.Ss)
    DRs,DSs = assemble_responses(ense, scrd, alpm; born_rule)
    DRabslim = mapslices(nanmax, abs.(DRs); dims=(2,3))[:,1,1]
    DSabslim = nanmax(abs.(DSs))
    DSlims = DSabslim.*(-1,1)

    fig = Figure(size=(350,600))
    lout = fig[1,1] = GridLayout()
    whmembs = whorl_members(ense.famtree, whorl)
    ssnaps1,tsnaps1 = snaps_of_member(ense.memlist[born_rule(whmembs)])
    t0 = tsnaps1[1]
    tsnaps1 .-= t0
    # Collect intensities and severities associated with this whorl only 
    Rstack = hcat(scrd.Rs[whmembs]...)
    dRstack = hcat(scrd.dRs[whmembs]...)
    DRstack = Rstack .- scrd.Rs[born_rule(whmembs)]
    Sstack = vcat(scrd.Ss[whmembs]...)
    dSstack = hcat(scrd.dSs[whmembs]...)
    DSstack = Sstack .- scrd.Ss[born_rule(whmembs)]
    pertstack = vcat(scrd.perts[whmembs])

    ax1 = Axis(lout[1,1]; thmax..., xlabel=@sprintf("𝑡−%.1f",t0), ylabel="𝑅(𝑡)=\n(½)𝑢(π,𝑡)²", ylabelrotation=0, xlabelvisible=false, xticklabelsvisible=false, limits=((tsnaps1[1],tsnaps1[end]), Rlims))
    ax2 = Axis(lout[2,1]; thmax..., xlabel=@sprintf("𝑡−%.1f",t0), ylabel="δ𝑆=\nδ[maxₜ𝑅(𝑡)]", ylabelrotation=0, xlabelvisible=true, limits=((tsnaps1[1],tsnaps1[end]), DSlims))
    tidx_resp = round.(Int64, range(1, length(tsnaps1); length=Ntresp+2)[2:end-1])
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
    vlines!.((ax1,ax2), tsnaps1[argmax(scrd.Rs[born_rule(whmembs)])]; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
    hlines!(ax1, scrd.Ss[born_rule(whmembs)]; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
    hlines!(ax2, 0; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
    for (iresp,itresp) in enumerate(tidx_resp)
        DRlims = DRabslim[itresp].*(-1,1)
        vlines!.((ax1,ax2), tsnaps1[itresp]; color=:deepskyblue, linewidth=0.5)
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
    ax4 = Axis(lout[2+Ntresp+1,1]; 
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
    for row = 3:(1+Ntresp)
        rowgap!(lout, row, 0)
    end
    rowgap!(lout, 2+Ntresp, 20)

    nrows = 3 + Ntresp
    rowsize!(lout, 1, Relative(1/4))
    rowsize!(lout, 2, Relative(1/6))
    rowsize!(lout, 2+Ntresp+1, Relative(1/6))

    save(joinpath(plotdir,"spaghetti_response_whorl$(whorl).png"), fig)
end

