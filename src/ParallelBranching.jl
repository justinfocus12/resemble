# A collection of Boostings, with a to-be-implemented rule of which tree and which leaf to split next (note that splitting a leaf spawns a new tree) 
# - should be flexible enough to allow Bayesian optimization
#
abstract type AbstractNextLimbWhorlRule end # which branching to split next. The word Limb here emphasizes the split is coming off the main line, keeping each Branching's graph depth to 1 
struct UniformLimbsWhorls <: AbstractNextLimbWhorlRule end
struct MultilevelSplitting <: AbstractNextLimbWhorlRule end # TODO put this into a different Algorithm definition, which extends ParallelBranching by composition
function build_fdic end
function get_limbfdic(fdic::AbstractMemberFDIC) end 

Base.@kwdef struct ParallelBranchingParams{NFr<:Real} <: AbstractAlgoParams
    limbalpm::BranchingParams{NFr}
end
function slug(alpm::ParallelBranchingParams{NFr}) where NFr<:Real
    s = @sprintf("ParallelBranching") # TODO add more bells an whistles in a concise way
    return s
end

Base.@kwdef struct ParallelBranchingScorecard{NFr<:Real} <: AbstractScorecard{NFr}
    # Same structure as BranchingScorecard, but each field gets concatenated 
    # convenience arrays to track tree structure 
    limbscrds::Vector{BranchingScorecard{NFr}} = []
    limb_by_memb::Vector{Int64} = [] # each trunk is associated with a different ParallelBranching instance 
    limbrank_by_memb::Vector{Int64} = [] # global-to-local address 
end
function fullsize(scrd::ParallelBranchingScorecard{NFr}) where NFr<:Real; return sum(fullsize(scrd.limbscrds)); end
function get_Nlimb(scrd::ParallelBranchingScorecard{NFr}) where NFr<:Real; return length(scrd.limb_by_memb); end
function get_limbsize(limbscrd::BranchingScorecard{NFr}) where NFr<:Real; return length(limbscrd.whorl_by_memb); end
function get_membs_by_limb(limb::Int64, scrd::ParallelBranchingScorecard{NFr}) where NFr<:Real; return findall(==(limb), scrd.limb_by_memb); end
function get_membs_by_whorl_limb(whorl::Int64, limb::Int64, ense::Ensemble, scrd::ParallelBranchingScorecard)
    isinlimb(memb) = (scrd.limb_by_memb[memb]==limb)
    isinwhorl(memb) = (scrd.limbscrds[limb].whorl_by_memb[scrd.limbrank_by_memb[memb]]==whorl)
    membs = findall(memb->(isinlimb(memb) && isinwhorl(memb)), 1:size(ense))
    return membs
end


function Base.push!(scrd::ParallelBranchingScorecard{NFr}, limbscrd::BranchingScorecard{NFr}) where NFr<:Real
    Nlimb = get_Nlimb(scrd)
    Nmemb_new = get_limbsize(limbscrd)
    append!(scrd.limb_by_memb, fill(1+Nlimb, Nmemb_new))
    push!(scrd.limbscrds, limbscrd)
end


function initialize_ensemble(limbfdics_root::Vector{TFDIC}, alpm::ParallelBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where {TFDIC<:AbstractMemberFDIC,NFr<:Real,}
    limb_by_memb = Vector{Int64}([])
    scrd = ParallelBranchingScorecard{NFr}()
    enses = Vector{Ensemble}([])
    for (i_root,limbfdic_root) in enumerate(limbfdics_root)
        limbense_root,limbscrd_root = initialize_ensemble(limbfdic_root, alpm.bralpms[i_root], phpm.brphpm)
        push!(enses, limbense_root)
        push!(scrd, limbscrd)
    end
    ense = reduce(cat, enses)
    return ense,scrd
end

# ----- examples of choosing next branch ----
# code that can go inside of "build_fdic"
function set_next_limb_whorl(rule::UniformLimbsWhorls,  ense::Ensemble, scrd::ParallelBranchingScorecard{NFr}, alpm::ParallelBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    Nlimb = get_Nlimb(scrd)
    limb_sizes = map(get_limbsize, scrd.limbscrds)
    limb = argmin(limb_sizes)
    Nast = length(scrd.limbscrds[limb].asts)
    whorl_populations = zeros(Int64, Nast)
    try
        whorl_populations .= map(whorl->length(get_membs_by_whorl_limb(whorl, limb, ense, scrd)), 1:Nast)
    catch err
        @infiltrate
        error()
    end

    whorl = argmax(scrd.limbscrds[limb].whorlcaps .- whorl_populations)
    return limb,whorl
end
# -----------------------------------------

function extend_ensemble!(ense::Ensemble, scrd::ParallelBranchingScorecard{NFr}, alpm::ParallelBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    new_member_info = build_fdic(ense, scrd, alpm, phpm)
    (; parentmemb) = new_member_info
    if isnothing(parentmemb) # the subroutine has decided to launch a new branching (not implemented in any of our own examples yet) 
        (; fdic_root,bralpm) = new_member_info
        limbense_root,limbscrd_root = initialize_ensemble(get_limbfdic(fdic_root),bralpm)
        append!(ense, limbense_root)
        push!(scrd,limbscrd_root,ense,alpm)
        return
    end
    (; fdic) = new_member_info
    evolve_algo_state!(ense, scrd, fdic, alpm, phpm; parentmemb)
end

function evolve_algo_state!(ense::Ensemble, scrd::ParallelBranchingScorecard{NFr}, fdic::AbstractMemberFDIC, alpm::ParallelBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}; parentmemb::Int64) where NFr<:Real
    # ---------- the main computation happens here ---------
    home_limb = scrd.limb_by_memb[parentmemb]
    evolve_algo_state!(ense, scrd.limbscrds[home_limb], fdic.limbfdic, alpm.limbalpm, phpm; parentmemb)
    push!(scrd.limb_by_memb, home_limb)
    push!(scrd.limbrank_by_memb, get_limbsize(scrd.limbscrds[home_limb]))
end

function plot_qoi_spaghetti!(
        ax::Axis,
        ense::Ensemble, scrd::ParallelBranchingScorecard{NFr}, alpm::ParallelBranchingParams{NFr}, qoiname::Symbol;
        limb::Int64,
        tofs::Function=identity, # time as a function of sime 
        dtofds::Function=identity, # time as a function of sime 
    ) where NFr<:Real
    membs = findall(==(limb),scrd.limb_by_memb)
    limbense,vmap = get_subensemble(ense,membs)
    limbscrd = scrd.limbscrds[limb]
    plot_qoi_spaghetti!(ax, limbense, limbscrd, alpm.limbalpm, qoiname,; tofs, dtofds)
end

