# A collection of Boostings, with a to-be-implemented rule of which tree and which leaf to split next (note that splitting a leaf spawns a new tree) 
# - should be flexible enough to allow Bayesian optimization
#
abstract type AbstractNextBranchWhorlRule end # which branching to split next 
struct UniformBranchesWhorls <: AbstractNextBranchWhorlRule end
struct ADOpt <: AbstractNextBranchWhorlRule end
function build_fdic end

Base.@kwdef struct ParallelBranchingParams{NFr<:Real} <: AbstractAlgoParams
    qoinames::NTuple{Nqoi,Symbol} where Nqoi # these must be shared across all the sub-alpms 
    bralpms::Vector{BranchingParams{NFr}} 
end
function slug(alpm::ParallelBranchingParams{NFr}) where NFr<:Real
    s = @sprintf("ParallelBranching") # TODO add more bells an whistles in a concise way
    return s
end

function fullsize(alpm::ParallelBranchingParams{NFr}) where NFr<:Real
    return sum(fullsize.(alpm.bralpms))
end


Base.@kwdef struct ParallelBranchingScorecard{NFr<:Real} <: AbstractScorecard{NFr}
    # Same structure as BranchingScorecard, but each field gets concatenated 
    perts::Vector{Vector{NFr}} = []
    simes_pert::Vector{Int64} = []
    # convenience arrays to track tree structure 
    whorl_by_memb::Vector{Int64} = [] # which whorl each member branches from. 
    branchrank_by_memb::Vector{Int64} = [] # each member's seniority within its own whorl
    # Additional global address information (redundant with Ensemble.addresses)
    branch_by_memb::Vector{Int64} = [] # each trunk is associated with a different ParallelBranching instance 
    qois::NamedTuple{qoinames,NTuple{Nqoi,Vector{Array{NFr}}}} where {qoinames,Nqoi} # (quantity of interest, ensemble member, sime)
end
function get_membs_by_whorl(whorl::Int64, branch::Int64, ense::Ensemble, scrd::ParallelBranchingScorecard)
    return findall(
                   memb->(
                          (ense.famtree.addresses[memb][1]==branch) & 
                          (scrd.whorl_by_memb[memb]==whorl)
                         ), 
                   1:enssize(ense)
                  )
end

function ParallelBranchingScorecard(alpm::ParallelBranchingParams{NFr}) where NFr<:Real
    qois = (; (qn=>Vector{Array{NFr}}([]) for qn=alpm.qoinames)...)
    return ParallelBranchingScorecard{NFr}(; qois)
end

function Base.push!(scrd::ParallelBranchingScorecard{NFr}, brscrd::BranchingScorecard{NFr}, ense::Ensemble, alpm::ParallelBranchingParams{NFr}) where NFr<:Real
    Nmemb = enssize(ense)
    for fieldname = (:perts,:simes_pert,:whorl_by_memb,:branchrank_by_memb)
        append!(getfield(scrd,fieldname),getfield(brscrd,fieldname))
    end
    for qoiname = alpm.qoinames
        append!(scrd.qois[qoiname], brscrd.qois[qoiname])
    end
    branch = ense.famtree.addresses[Nmemb][1]
    push!(scrd.branch_by_memb, branch)
    push!(scrd.branchrank_by_memb, 1)
end


function initialize_ensemble(brfdics_root::Vector{<:AbstractMemberFDIC}, alpm::ParallelBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    ense = Ensemble_DisjointUnion()
    branch_by_memb = Int64[]
    scrd = ParallelBranchingScorecard(alpm)  
    for (i_root,brfdic_root) in enumerate(brfdics_root)
        brense_root,brscrd_root = initialize_ensemble(brfdic_root, alpm.bralpms[i_root], phpm.brphpms[i_root])
        append!(ense, brense_root)
        push!(scrd, brscrd_root, ense, alpm)
    end
    return ense,scrd
end

# ----- examples of choosing next branch ----
# code that can go inside of "build_fdic"
function set_next_branch_whorl(nbwr::UniformBranchesWhorls,  ense::Ensemble, scrd::ParallelBranchingScorecard{NFr}, alpm::ParallelBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    branch_sizes = subenssizes(ense)
    branch = argmin(branch_sizes)
    Nast = length(alpm.bralpms[branch].asts)
    whorl_populations = zeros(Int64, Nast)
    try
        whorl_populations .= map(whorl->length(get_membs_by_whorl(whorl, branch, ense, scrd)), 1:Nast)
    catch err
        @infiltrate
        error()
    end

    whorl = argmax(alpm.bralpms[branch].whorlcaps .- whorl_populations)
    return branch,whorl
end
function set_next_branch_whorl(nbwr::ADOpt,  ense::Ensemble, scrd::ParallelBranchingScorecard{NFr}, alpm::ParallelBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    # TODO us automatic differentiation to choose the best next whorl and branch to perturb
    return branch,whorl
end
# -----------------------------------------

function extend_ensemble!(ense::Ensemble, scrd::ParallelBranchingScorecard{NFr}, alpm::ParallelBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    new_member_info = build_fdic(ense, scrd, alpm, phpm)
    (; parentmemb) = new_member_info
    if isnothing(new_member_info.parentmemb) # the subroutine has decided to launch a new branching (not implemented in any of our own examples yet) 
        (; fdic_root,bralpm,brphpm) = new_member_info
        brense_root,brscrd_root = initialize_ensemble(fdic_root.brfdic,bralpm)
        append!(ense, brense_root)
        push!(scrd,brscrd_root,ense,alpm)
        push!(phpm.brphpms, brphpm)
        return
    end
    (; fdic) = new_member_info
    evolve_algo_state!(ense, scrd, fdic, alpm, phpm; parentmemb)
end

function evolve_algo_state!(ense::Ensemble, scrd::ParallelBranchingScorecard{NFr}, fdic::AbstractMemberFDIC, alpm::ParallelBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}; parentmemb::Int64) where NFr<:Real
    # ---------- the main computation happens here ---------
    home_branch = ense.famtree.addresses[parentmemb][1]
    qois = integrate_and_observe(home_branch, phpm, fdic, alpm) 
    # ------------------------------------------------------
    for qoiname = alpm.qoinames
        push!(scrd.qois[qoiname], qois[qoiname])
    end
    push!(scrd.perts, get_pert(fdic.brfdic))
    push!(scrd.simes_pert, get_sime_pert(fdic.brfdic))
    ast_new = alpm.bralpms[home_branch].sime_target-get_sime_pert(fdic.brfdic)
    whorl = findfirst(==(ast_new), alpm.bralpms[home_branch].asts)
    push!(scrd.whorl_by_memb, whorl) 
    whorl_size = length(get_membs_by_whorl(whorl, home_branch, ense, scrd))
    push!(scrd.branchrank_by_memb, whorl_size+1)
    add_member!(ense, EnsembleMember(fdic, get_sime_init(fdic.brfdic), get_duration(fdic.brfdic,alpm.bralpms[home_branch])); parentmemb)
end
