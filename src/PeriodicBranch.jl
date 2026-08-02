include("./ModAlg.jl")
import Enzyme as Enz

Base.@kwdef struct PeriodicBranchParams{NFr<:Real} <: AbstractAlgoParams
    pert_scale::NFr # Same scale factor applied to different components of a multivariable perturbations 
    sime_root::Int64  # sime for "snapshot time": (physical time) / (snapshot interval)
    Nsnap_trunk::Int64 # how long to integrate after initialization (this could be spinup)
    Nsnap_branch::Int64
    Nbranch::Ref{Int64} # we might want to extend the number of branches 
    Nsnap_interwhorl::Int64 # or maybe "interwhorl"
    Nwhorl::Ref{Int64} # we might want to extend the number of whorls / trunk segments 
end
function fullsize(alpm::PeriodicBranchParams)
    return 1 + alpm.Nwhorl[] * (alpm.Nbranch[] + 1)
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

function initialize_ensemble(fdic_root::AbstractMemberFDIC, alpm::PeriodicBranchParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    ense = Ensemble()
    scrd = PeriodicBranchScorecard(NFr)
    # ------------ the main computation happens here ----
    dRsnaps,Rsnaps,dS,S = integrate_and_observe(phpm, fdic_root) #
    # ----------------------------------------------
    push!(scrd.perts, fdic_root.pert)
    push!(scrd.Rs, Rsnaps)
    push!(scrd.dRs, dRsnaps)
    push!(scrd.Ss, S)
    push!(scrd.dSs, dS)
    add_member!(ense, EnsembleMember(fdic_root, alpm.sime_root, alpm.Nsnap_trunk); parent=nothing)
    return ense, scrd
end


function extend_ensemble!(ense::Ensemble, scrd::PeriodicBranchScorecard{NFr}, alpm::PeriodicBranchParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    Nmemb = enssize(ense)
    @assert Nmemb>0
    Nwh = num_whorls(ense.famtree)
    if Nwh < alpm.Nwhorl[]
        whorl = Nwh + 1 # which whorl to grow from 
    else
        widths = whorl_widths(ense.famtree)
        whorl = findfirst(<(alpm.Nbranch[]+1), widths)
    end
    ancestor = reduce((anc,_)->Graphs.outneighbors(ense.famtree, anc)[1], 1:whorl-1; init=1)
    ancEM = ense.memlist[ancestor]
    sime_init = ancEM.sime_init + ancEM.Nsnap - 1
    branch = length(Graphs.outneighbors(ense.famtree, ancestor)) 
    pert = alpm.pert_scale * NFr(van_der_corput(branch+1) - 1//2)
    Nsnap = (branch == 0 ? alpm.Nsnap_interwhorl : alpm.Nsnap_branch)
    @show ancestor,sime_init,branch,Nsnap
    fdic = build_fdic_from_ancestor(ancEM.fdic, Nsnap, Nmemb, pert, alpm, phpm) # more generally, make this a function of scrd, e.g., for adaptive optimization  
    # ---------- the main computation happens here ---------
    dRsnaps,Rsnaps,dS,S = integrate_and_observe(phpm, fdic) 
    # ------------------------------------------------------
    push!(scrd.perts, fdic.pert)
    push!(scrd.Rs, Rsnaps)
    push!(scrd.dRs, dRsnaps)
    push!(scrd.Ss, S)
    push!(scrd.dSs, dS)
    add_member!(ense, EnsembleMember(fdic, sime_init, Nsnap); parent=ancestor)
end


# ----------- Post-analysis methods --------------
function severity_from_intensity(R::Vector{NFr}) where NFr<:Real
    # if this depends on additional parameters of the specific application, capture those dependencies from the local scope 
    return error("must implement severity function")
end




