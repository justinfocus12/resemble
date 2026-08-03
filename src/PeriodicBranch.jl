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

function assemble_responses(scrd::PeriodicBranchScorecard{NFr}, ense::Ensemble, alpm::PeriodicBranchParams{NFr}) where NFr<:Real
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


function extend_ensemble!(ense::Ensemble, scrd::PeriodicBranchScorecard{NFr}, alpm::PeriodicBranchParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    Nmemb = enssize(ense)
    @assert Nmemb>0
    born_rule = first
    Nwhorl = num_whorls(ense.famtree; born_rule=born_rule)
    if Nwhorl < alpm.Nwhorl[]
        whorl = Nwhorl + 1 # which whorl to grow from 
    else
        widths = whorl_widths(ense.famtree; born_rule=born_rule)
        whorl = findfirst(<(alpm.Nbranch[]), widths)
    end
    parent = reduce((anc,_)->born_rule(Graphs.outneighbors(ense.famtree, anc)), 1:whorl-1; init=1)
    parentEM = ense.memlist[parent]
    sime_init = parentEM.sime_init + parentEM.Nsnap - 1
    branch = length(Graphs.outneighbors(ense.famtree, parent)) 
    pert = alpm.pert_scale * NFr(van_der_corput(branch+1) - 1//2)
    fdic = build_fdic_from_parent(parentEM.fdic, alpm.Nsnap_branch, Nmemb, pert, alpm, phpm)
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

# ----------- Post-analysis methods --------------
function severity_from_intensity(R::Vector{NFr}) where NFr<:Real
    # if this depends on additional parameters of the specific application, capture those dependencies from the local scope 
    return error("must implement severity function")
end




