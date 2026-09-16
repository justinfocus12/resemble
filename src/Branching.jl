
Base.@kwdef struct BranchingParams{NFr<:Real} <: AbstractAlgoParams
    sime_root::Int64
    sime_target::Int64 # e.g., timing of the peak of the progenitor (DS) 
    Nsnap_asts::NTuple{Nast,Int64} where Nast # the list of possible ASTs to try 
    Nsnap_bst::Int64 
    Nbranch::Ref{Int64} 
    sime_peak_max_drift::Int64
    #Nparent::Ref{Int64} rather than having multiple parents in one "algorithm", we will implement EnsembleBranching by composition with a higher-order algorithm 
end

function fullsize(alpm::BranchingParams)
    return alpm.Nbranch[]
end

function slug(alpm::BranchingParams)
    s = @sprintf("ast%d-%d", alpm.Nsnap_asts[[1,end]]..., alpm.Nsnap_bst)
    return s
end

Base.@kwdef struct BranchingScorecard{NFr} <: AbstractScorecard{NFr}
    perts::Vector{Vector{NFr}} 
    simes_pert::Vector{Rational{Int64}} 

    Rs::Vector{Vector{NFr}} # time-dependent intensity function for each ensemble member 
    Rs_jac::Vector{Matrix{NFr}} # Jacobians (computed with autodiff)
    Ss::Vector{NFr} # peak intensities 
    Ss_jac::Vector{Vector{NFr}}
    simes_peak::Vector{Rational{Int64}}

    # Leave the specific storage mechanism for the trunk up to the application. 
    Rs_trunk::Vector{NFr}
    S_trunk::NFr
    sime_peak_trunk::Vector{Rational{Int64}}
end

function initialize_ensemble(fdic_root::AbstractMemberFDIC, alpm::BranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    ense = Ensemble()
    scrd = PeriodicBranchingScorecard(NFr)
    evolve_algo_state!(ense, scrd, fdic_root, alpm.sime_root, alpm.sime_target-#TODO, nothing, alpm, phpm)
    return ense, scrd
end


function extend_ensemble!(ense::Ensemble, scrd::PeriodicBranchingScorecard{NFr}, alpm::PeriodicBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}, trajdir::String) where NFr<:Real
    Nmemb = enssize(ense)
    @assert Nmemb>0
    parent = which_branch_to_extend(ense, scrd, alpm)
    parentEM = ense.memlist[parent]
    sime_init = parentEM.sime_init + parentEM.Nsnap - 1
    branch = length(Graphs.outneighbors(ense.famtree, parent)) + 1
    #pert = phpm.pert_scale * NFr(van_der_corput(branch+1) - 1//2)
    fdic = build_fdic_from_parent(parentEM.fdic, alpm.Nsnap_branch, Nmemb, branch, alpm, phpm, trajdir)
    evolve_algo_state!(ense, scrd, fdic, sime_init, alpm.Nsnap_branch, parent, alpm, phpm)
end

function evolve_algo_state!(ense::Ensemble, scrd::PeriodicBranchingScorecard{NFr}, fdic::AbstractMemberFDIC, sime_init::Int64, Nsnap::Int64, parent::Ornt{Int64}, alpm::PeriodicBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    # ---------- the main computation happens here ---------
    Rsnaps_jac,Rsnaps,S_jac,S = integrate_and_observe(phpm, fdic) 
    # ------------------------------------------------------
    push!(scrd.perts, fdic.pert)
    push!(scrd.Rs, Rsnaps)
    push!(scrd.Rs_jac, Rsnaps_jac)
    push!(scrd.Ss, S)
    push!(scrd.Ss_jac, S_jac)
    add_member!(ense, EnsembleMember(fdic, sime_init, Nsnap); parent=parent)
end

function build_fdic_from_parent(fdic_anc::AbstractMemberFDIC, Nsnap::Int64, Nmemb::Int64, branch::Int64, alpm::PeriodicBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}, trajdir::String) where NFr<:Real
    return error("must implement build_fdic_from_parent")
end

