# A collection of Boostings, with a to-be-implemented rule of which tree and which leaf to split next (note that splitting a leaf spawns a new tree) 
# - should be flexible enough to allow Bayesian optimization
#
abstract type AbstractNextBranchWhorlRule end # which branching to split next 
struct UniformBranchesWhorls <: AbstractNextBranchWhorlRule end

Base.@kwdef struct ParallelBranchingParams{NFr<:Real} <: AbstractAlgoParams
    qoinames::Ntuple{Nqoi,Symbol} where Nqoi # these must be shared across all the sub-alpms 
    bralpms::Vector{BranchingParams} 
end
function slug(alpm::ParallelBranchingParams{NFr}) where NFr<Real
    s = @sprintf("ParallelBranching") # TODO add more bells an whistles in a concise way
    return s
end

function fullsize(alpm::ParallelBranchingParams{NFr}) where NFr<Real
    return sum(fullsize.(alpm.bralpms))
end


Base.@kwdef struct ParallelBranchingScorecard{NFr<:Real} <: AbstractScorecard
    brscrds::Vector{BranchingScorecard} = []
    qoiccdfs::NamedTuple{qoinames,NTuple{Vector{CCDF},Nqoi}} where {qoinames,Nqoi}
    trunk_by_memb::Vector{Int64} = [] # each trunk is associated with a different ParallelBranching instance 
end

function initialize_ensemble(fdics_root::Vector{AbstractMemberFDIC}, alpm::ParallelBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    ense = Ensemble_DisjointUnion()
    scrd = ParallelBranchingScorecard()
    qoiccdfs = (; (qn=>Vector{CCDF}([]) for qn=alpm.qoinames)...)
    for (i_root,fdic_root) in enumerate(fdics_root)
        ense_root,scrd_root = initialize_ensemble(fdic_root, alpm.bralpms[i_root], phpm.brphpms[i_root])
        append!(ense, ense_root)
        append!(scrd.brscrds, scrd_root)
        for qn = alpm.qoinames
            append!(scrd.qoiccdfs[qn], CCDF_empty())
        end
    end
end

# ----- example of choosing next branch ----
function set_next_branch_whorl(nebr::UniformBranchesWhorls,  ense::Ensemble, scrd::ParallelBranchingScorecard{NFr}, alpm::ParallelBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    branch_sizes = nsubenssizes(ense)
    branch = argmin(branch_sizes)
    whorl = set_next_ast(UniformBranches(), scrd.brscrds[branch], alpm.bralpms[branch])
    return branch,whorl
end
# -----------------------------------------

function extend_ensemble!(nebr::AbstractNextBranchRule, ense::Ensemble, scrd::ParallelBranchingScorecard{NFr}, alpm::ParallelBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    branch,whorl = set_next_branch_whorl(nebr, ense, scrd, alpm, phpm)
    if ib <= Resemble.numdigs(ense)
        fdic = build_fdic_from_trunk(subense, scrd.brscrds[ib], alpm.bralpms[ib], phpm.brphpms[ib])
        # TODO make a higher-level function to build the fdic from trunk (and call them trunks, not branches)





end
