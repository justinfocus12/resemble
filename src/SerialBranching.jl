# A collection of Boostings, with a to-be-implemented rule of which tree and which leaf to split next (note that splitting a leaf spawns a new tree) 
# - should be flexible enough to allow Bayesian optimization
#
abstract type AbstractNextLeif end # which member (leaf of the tree) to split next, so the descending family explores beyond the edge of what's known. Could have also calld it "Erik" and the resulting child "Leif"
struct MaximumScorer <: AbstractNextLeif end
function build_fdic end
function get_brfdic(fdic::AbstractMemberFDIC) end 

Base.@kwdef struct SerialBranchingParams{NFr<:Real} <: AbstractAlgoParams
    bralpms::Vector{BranchingParams{NFr}}  # will be extended one by one as the tree grow 
    maxdepth::Int64 # How many generations to go 
end
function slug(alpm::SerialBranchingParams{NFr}) where NFr<:Real
    s = @sprintf("SerialBranching") # TODO add more bells an whistles in a concise way
    return s
end

function fullsize(alpm::SerialBranchingParams{NFr}) where NFr<:Real
    return sum(fullsize.(alpm.bralpms)) # TODO allow specifying more when more uniform branching-level parameters are assumed across generations 
end


Base.@kwdef struct SerialBranchingScorecard{NFr<:Real} <: AbstractScorecard{NFr}
    # Same structure as BranchingScorecard, but each field gets concatenated 
    perts::Vector{Vector{NFr}} = []
    simes_pert::Vector{Int64} = []
    # convenience arrays to track tree structure 
    branchrank_by_memb::Vector{Int64} = [] # each member's seniority within its own whorl
    whorl_by_memb::Vector{Int64} = [] # which whorl each member branches from. 
    # Additional global address information (redundant with Ensemble.addresses)
    generation_by_memb::Vector{Int64} = [] # each member is born at a certain generation. Member 1 has generation 1.
    qois::NamedTuple{qoinames,NTuple{Nqoi,Vector{Array{NFr}}}} where {qoinames,Nqoi} # (quantity of interest, ensemble member, sime)
end
function get_membs_by_whorl_generation(whorl::Int64, generation::Int64, ense::Ensemble, scrd::SerialBranchingScorecard)
    return findall(
                   memb->(
                          (scrd.generation_by_memb[memb]==limb) & 
                          (scrd.whorl_by_memb[memb]==whorl)
                         ), 
                   1:size(ense)
                  )
end

function get_membs_by_generation(generation::Int64, scrd::SerialBranchingScorecard{NFr}) where NFr<:Real
    return findall(==(generation), scrd.generation_by_memb)
end

function get_generation_brscrd(scrd::SerialBranchingScorecard{NFr}, generation::Int64, ) where NFr<:Real
    membs = get_membs_by_generation(generation, scrd)
    brscrd = BranchingScorecard{NFr}(;
                                     perts=scrd.perts[membs],
                                     simes_pert=scrd.simes_pert[membs],
                                     branchrank_by_memb=scrd.branchrank_by_memb[membs],
                                     whorl_by_memb=scrd.whorl_by_memb[membs],
                                     qois=(; (qoiname=>scrd.qois[qoiname][membs] for qoiname=keys(scrd.qois))...)
                                    )
    return brscrd
end


#=
function Base.push!(scrd::SerialBranchingScorecard{NFr}, brscrd::BranchingScorecard{NFr}) where NFr<:Real
    Nmemb = length(scrd.whorl_by_memb)
    Nlimb = reduce(max, scrd.limb_by_memb; init=0)
    brNmemb = length(brscrd.whorl_by_memb)
    for fieldname = (:perts,:simes_pert,:branchrank_by_memb,:whorl_by_memb,)
        append!(getfield(scrd,fieldname),getfield(brscrd,fieldname))
    end
    append!(scrd.limb_by_memb, fill(1+Nlimb, brNmemb))

    for qoiname = keys(scrd.qois)
        append!(scrd.qois[qoiname], brscrd.qois[qoiname])
    end
end
=#


function initialize_ensemble(fdic_root::AbstractMemberFDIC, alpm::SerialBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    generation_by_memb = Vector{Int64}([])
    scrd = SerialBranchingScorecard{NFr}(qois=(; (qoiname=>Vector{Array{NFr}}([]) for qoiname=alpm.qoinames)...))
    ense,scrd = initialize_ensemble(brfdic_root, alpm.bralpms[i_root], phpm.brphpm)
    push!(enses, brense_root)
    push!(scrd, brscrd_root)
    ense = reduce(cat, enses)
    return ense,scrd
end

# ----- examples of choosing next branch ----
# code that can go inside of "build_fdic"
function set_next_limb_whorl(rule::UniformLimbsWhorls,  ense::Ensemble, scrd::SerialBranchingScorecard{NFr}, alpm::SerialBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    Nlimb = length(alpm.bralpms)
    limb_sizes = map(limb->sum(==(limb), scrd.limb_by_memb), 1:Nlimb)
    limb = argmin(limb_sizes)
    Nast = length(alpm.bralpms[limb].asts)
    whorl_populations = zeros(Int64, Nast)
    try
        whorl_populations .= map(whorl->length(get_membs_by_whorl_limb(whorl, limb, ense, scrd)), 1:Nast)
    catch err
        @infiltrate
        error()
    end

    whorl = argmax(alpm.bralpms[limb].whorlcaps .- whorl_populations)
    return limb,whorl
end
function set_next_limb_whorl(rule::ADOpt,  ense::Ensemble, scrd::SerialBranchingScorecard{NFr}, alpm::SerialBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    # TODO us automatic differentiation to choose the best next whorl and branch to perturb
    return branch,whorl
end
# -----------------------------------------

function extend_ensemble!(ense::Ensemble, scrd::SerialBranchingScorecard{NFr}, alpm::SerialBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    new_member_info = build_fdic(ense, scrd, alpm, phpm)
    (; parentmemb) = new_member_info
    if isnothing(parentmemb) # the subroutine has decided to launch a new branching (not implemented in any of our own examples yet) 
        (; fdic_root,bralpm) = new_member_info
        brense_root,brscrd_root = initialize_ensemble(get_brfdic(fdic_root),bralpm)
        append!(ense, brense_root)
        push!(scrd,brscrd_root,ense,alpm)
        return
    end
    (; fdic) = new_member_info
    evolve_algo_state!(ense, scrd, fdic, alpm, phpm; parentmemb)
end

function evolve_algo_state!(ense::Ensemble, scrd::SerialBranchingScorecard{NFr}, fdic::AbstractMemberFDIC, alpm::SerialBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}; parentmemb::Int64) where NFr<:Real
    # ---------- the main computation happens here ---------
    home_limb = scrd.limb_by_memb[parentmemb]
    qois = integrate_and_observe(home_limb, phpm, fdic, alpm) 
    # ------------------------------------------------------
    for qoiname = keys(scrd.qois)
        push!(scrd.qois[qoiname], qois[qoiname])
    end
    push!(scrd.perts, get_pert(get_brfdic(fdic)))
    push!(scrd.simes_pert, get_sime_pert(get_brfdic(fdic)))
    ast_new = alpm.bralpms[home_limb].sime_target-get_sime_pert(get_brfdic(fdic))
    whorl = findfirst(==(ast_new), alpm.bralpms[home_limb].asts)
    push!(scrd.whorl_by_memb, whorl) 
    whorl_size = length(get_membs_by_whorl_limb(whorl, home_limb, ense, scrd))
    push!(scrd.branchrank_by_memb, whorl_size+1)
    push!(scrd.limb_by_memb, home_limb)
    brfdic = get_brfdic(fdic)
    add_member!(ense, EnsembleMember(fdic, get_sime_init(brfdic), get_duration(brfdic,alpm.bralpms[home_limb])); parentmemb)
end

function plot_qoi_spaghetti!(
        ax::Axis,
        ense::Ensemble, scrd::SerialBranchingScorecard{NFr}, alpm::SerialBranchingParams{NFr}, qoiname::Symbol;
        limb::Int64,
        tofs::Function=identity, # time as a function of sime 
        dtofds::Function=identity, # time as a function of sime 
    ) where NFr<:Real
    membs = findall(==(limb),scrd.limb_by_memb)
    brense,vmap = get_subensemble(ense,membs)
    brscrd = get_limb_brscrd(scrd, limb)
    plot_qoi_spaghetti!(ax, brense, brscrd, alpm.bralpms[limb], qoiname,; tofs, dtofds)
end

