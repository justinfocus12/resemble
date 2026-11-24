struct ExponentialTilt{NFr<:Real} <: AbstractNextSplitRule
    inversetemp::NFr  # exp(inversetemp * score) 
end


Base.@kwdef struct DiffusionMonteCarloParams{NFr<:Real} <: AbstractAlgoParams{NFr}
    branalpm::BranchingParams{NFr}
    Nfam::Int64 # number of distinct families which will lead to a new lineage 
    Ngen::Int64 # How many generations (assume for simplicity all generations have same age, as set by the global branalpm algorithm) 
end
function slug(DiffusionMonteCarloParams{NFr}) where NFr<:Real
    return @sprintf("DMC_fam%d_gen%d", slug(branalpm), Nfam, Ngen)
end
function compute_membscore(
        qois_lineage::NamedTuple{qoinames,NTuple{Nqoi,Array{NFr}}} # full history of qois
        alpm::MultilevelSplittingParams{NFr}, 
        phpm::AbstractPhysicsParams{NFr},
    ) where {
             NFr<:Real,
             qoinames,
             Nqoi
            }
end

Base.@kwdef struct DiffusionMonteCarloScorecard{NFr<:Real} <: AbstractScorecard{NFr}
    rng::Random.AbstractRNG = Random.MersenneTwister(914)
    branscrds::Vector{BranchingScorecard{NFr}} 
    # Track which member belongs to which branch 
    bran_by_memb::Vector{Int64}
    membs_by_bran::Vector{Vector{Int64}} = []
    branrank_by_memb::Vector{Int64} = [] # get a member's address within its branch 
    # Track which generation each branch comes from 
    gen_by_bran::Vector{Int64}
    brans_by_gen::Vector{Vector{Int64}} = []

    membscores::Vector{NFr} = [] # this includes the lineage 
    membweights::Vector{NFr} = [] # this also includes the lineage, and will be used for estimators at the end time 

    parentqueue::Queue{Int64} = Queue{Int64}()
end

function get_membqois(memb::Int64, scrd::DiffusionMonteCarloScorecard{NFr}) where NFr<:Real
    branrank = scrd.branrank_by_memb[memb]
    home_bran = scrd.bran_by_memb[memb]
    return get_membqois(branrank, scrd.branscrds[home_bran])
end
function fullsize(alpm::DiffusionMonteCarloParams{NFr}, scrd::DiffusionMonteCarloScorecard{NFr}) where NFr<:Real
    return alpm.Ngen * alpm.Nfam 
end

function initialize_ensemble(
        branscrds_init::Vector{BranchingScorecard{NFr}}, # these are not populated yet 
        fdics_root::Vector{<:AbstractMemberFDIC}, 
        alpm::DiffusionMonteCarloParams{NFr}, 
        phpm::AbstractPhysicsParams{NFr},
        ;
        rngseed::Int64,
    ) where NFr<:Real
    z = zip(map(bran->initialize_ensemble(branscrds_init[bran], fdics_root[bran], alpm.branalpm, phpm.branphpm), 1:Nbran)...)
    branenses,branscrds  = z
    membscores = map(bran->compute_membscore(
                                             get_membqois(1, branscrds[bran]), 
                                             alpm, phpm
                                            ), 
                     1:Nbran
                    )
    membweights = ones(NFr, Nbran) # all parents get same weight. Their descendants will have different weights
    ense = reduce(cat, branenses)
    rng = Random.MersenneTwister(rngseed)
    scrd = DiffusionMonteCarloScorecard(; 
                                        rng,
                                        branscrds=[branscrds...], 
                                        bran_by_memb=collect(1:Nbran), 
                                        membs_by_bran = map(bran->[bran], 1:Nbran),
                                        branrank_by_memb = ones(Int64, Nbran),
                                        gen_by_bran = ones(Int64, Nbran),
                                        brans_by_gen = [collect(1:Nbran)],
                                        membscores, 
                                        membweights,
                                       )
    return ense,scrd
end

function set_next_split(rule::ExponentialTilt{NFr}, ense::Ensemble, scrd::DiffusionMonteCarloScorecard{NFr}, alpm::DiffusionMonteCarloParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    if isempty(scrd.parentqueue)
        # sample however many parents are needed per generation, with weights given by softmax
        Ngen = length(scrd.brans_by_gen)
        brans_leaf = scrd.brans_by_gen[Ngen]
        membs_leaf = reduce(vcat, map(bran->scrd.membs_by_bran[bran], brans_leaf))
        split_probs = softmax(rule.inversetemp.*scrd.membscores[membs_leaf])
        spcs = cumsum(split_probs)
        Us = Random.rand(rng, NFr, alpm.Nbran)
        for i = 1:alpm.Nbran
            DaSt.enqueue!(scrd.parentqueue, searchsortedfirst(spcs, Us[i]))
        end
        parentmemb = DaSt.dequeue!(scrd.parentqueue)

            


end

function evolve_algo_state!()
end


