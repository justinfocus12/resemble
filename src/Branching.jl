# functions that must be implemented 
function get_pert end
function get_sime_init end
#

Base.@kwdef struct BranchingParams{NFr<:Real} <: AbstractAlgoParams
    sime_root::Int64
    sime_target::Int64 # e.g., timing of the peak of the progenitor (DS) 
    asts::NTuple{Nast,Int64} where Nast # the list of possible ASTs to try (measured in snap intervals)
    bst::Int64 
    Nbranch_per_ast::Ref{Int64} 
    sime_peak_max_drift::Int64
    #Nparent::Ref{Int64} rather than having multiple parents in one "algorithm", we will implement EnsembleBranching by composition with a higher-order algorithm 
end

function fullsize(alpm::BranchingParams)
    return 1 + alpm.Nbranch_per_ast[] * length(alpm.asts) 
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
    # fdic_root must have an initial time at least Nsnap_asts[end] before the event. To minimize extra computation,  
    ense = Ensemble()
    scrd = PeriodicBranchingScorecard(NFr)
    evolve_algo_state!(ense, scrd, fdic_root, alpm.sime_root, alpm.sime_target-alpm.sime_root+alpm.bst+1) #TODO, nothing, alpm, phpm)
    return ense, scrd
end


function extend_ensemble!(ense::Ensemble, scrd::PeriodicBranchingScorecard{NFr}, alpm::PeriodicBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}, trajdir::String) where NFr<:Real
    # Allow the application code to either replicate part of trunk, or start afresh
    Nmemb = enssize(ense)
    @assert Nmemb>0
    trunkEM = ense.memlist[1]
    # determine which AST is next on the docket 
    Nbranch_sofar_total = length(Graphs.outneighbors(ense.famtree, parent))
    i_ast = mod(Nbranch_sofar_total, length(alpm.asts)) + 1
    i_branch_at_this_ast = div(Nbranch_sofar_total, length(alpm.asts)) + 1
    sime_pert = alpm.sime_target - alpm.asts[i_ast] #parentEM.sime_init + parentEM.Nsnap - 1
    #pert = phpm.pert_scale * NFr(van_der_corput(branch+1) - 1//2)
    fdic = build_fdic_from_trunk(trunkEM.fdic, sime_pert, i_branch_at_ast, Nmemb, alpm, phpm, trajdir)
    evolve_algo_state!(ense, scrd, fdic, alpm.Nsnap_branch, parent, alpm, phpm)
end

function evolve_algo_state!(ense::Ensemble, scrd::PeriodicBranchingScorecard{NFr}, fdic::AbstractMemberFDIC, Nsnap::Int64, parent::Ornt{Int64}, alpm::PeriodicBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    # ---------- the main computation happens here ---------
    Rsnaps_jac,Rsnaps,S_jac,S = integrate_and_observe(phpm, fdic) 
    # ------------------------------------------------------
    push!(scrd.perts, get_pert(fdic))
    push!(scrd.Rs, Rsnaps)
    push!(scrd.Rs_jac, Rsnaps_jac)
    push!(scrd.Ss, S)
    push!(scrd.Ss_jac, S_jac)
    add_member!(ense, EnsembleMember(fdic, get_sime_init(fdic,alpm), Nsnap); parent=parent)
end


