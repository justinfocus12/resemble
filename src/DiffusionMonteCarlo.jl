struct ExponentialTilt <: AbstractNextSplitRule
    inversetemp  # exp(inversetemp * score) 
end
function slug(nextsplitrule::ExponentialTilt); return @sprintf("%.1f",nextsplitrule.inversetemp); end

Base.@kwdef struct DiffusionMonteCarloParams{NFr<:Real} <: AbstractAlgoParams
    branalpm::BranchingParams{NFr}
    Nbran::Int64 # number of distinct families which will lead to a new lineage 
    horizon_pergen::Int64 # How long a single generation lasts 
    Ngen::Int64 # How many generations (assume for simplicity all generations have same age, as set by the global branalpm algorithm) 
end
function slug(alpm::DiffusionMonteCarloParams{NFr}) where NFr<:Real
    return replace(@sprintf("DMC_nbr%d_gen%d_hrz%d_ivt%.1f", alpm.Nbran, alpm.Ngen, alpm.horizon_pergen, alpm.branalpm.nextsplitrule.inversetemp), "."=>"p")
end
function label(alpm::DiffusionMonteCarloParams{NFr}) where NFr<:Real
    return @sprintf("DMC, tilt = %.1f", alpm.branalpm.nextsplitrule.inversetemp)
end
function compute_membscore(
        qois_lineage, #::NamedTuple{qoinames,NTuple{Nqoi,Array{NFr}}}, # full history of qois
        alpm, #::DiffusionMonteCarloParams{NFr}, 
        phpm, #::AbstractPhysicsParams{NFr},
    )# where {NFr<:Real,qoinames,Nqoi}
end

Base.@kwdef struct DiffusionMonteCarloScorecard{NFr<:Real} <: AbstractScorecard{NFr}
    rng::Random.AbstractRNG = Random.MersenneTwister(914)
    branscrds::Vector{BranchingScorecard{NFr}} 
    # Track which member belongs to which branch 
    bran_by_memb::Vector{Int64}
    membs_by_bran::Vector{Vector{Int64}} = []
    branrank_by_memb::Vector{Int64} = [] # get a member's address within its branch 
    # Track which generation each branch comes from 
    gen_by_memb::Vector{Int64}
    membs_by_gen::Vector{Vector{Int64}} = []

    membscores::Vector{Vector{NFr}} = [] # this includes the lineage 
    membweights::Vector{NFr} = [] # this also includes the lineage, and will be used for estimators at the end time 
    returnperiod_base::NFr

    parentqueue::DaSt.Queue{Tuple{Int64,NFr}} = DaSt.Queue{Tuple{Int64,NFr}}() # stores both parents and their weights 
end

function get_membqois(memb::Int64, scrd::DiffusionMonteCarloScorecard{NFr}) where NFr<:Real
    branrank = scrd.branrank_by_memb[memb]
    home_bran = scrd.bran_by_memb[memb]
    return get_membqois(branrank, scrd.branscrds[home_bran])
end
function fullsize(scrd::DiffusionMonteCarloScorecard{NFr}, alpm::DiffusionMonteCarloParams{NFr}, ) where NFr<:Real
    return alpm.Ngen * alpm.Nbran 
end

function initialize_ensemble(
        branscrds_init::Vector{BranchingScorecard{NFr}}, # these are not populated yet 
        fdics_root::Vector{<:AbstractMemberFDIC}, 
        alpm::DiffusionMonteCarloParams{NFr}, 
        phpm::AbstractPhysicsParams{NFr},
        ;
        rngseed::Int64,
        returnperiod_base::NFr,
    ) where NFr<:Real
    z = zip(map(bran->initialize_ensemble(branscrds_init[bran], fdics_root[bran], alpm.branalpm, phpm.branphpm), 1:alpm.Nbran)...)
    branenses,branscrds  = z
    membscores = map(bran->compute_membscore(
                                             get_membqois(1, branscrds[bran]), 
                                             alpm, phpm
                                            ), 
                     1:alpm.Nbran
                    )
    membweights = ones(NFr, alpm.Nbran) # all parents get same weight. Their descendants will have different weights
    ense = reduce(cat, branenses)
    rng = Random.MersenneTwister(rngseed)
    scrd = DiffusionMonteCarloScorecard{NFr}(; 
                                             rng,
                                             branscrds=[branscrds...], 
                                             bran_by_memb=collect(1:alpm.Nbran), 
                                             membs_by_bran = map(bran->[bran], 1:alpm.Nbran),
                                             branrank_by_memb = ones(Int64, alpm.Nbran),
                                             gen_by_memb = ones(Int64, alpm.Nbran),
                                             membs_by_gen = [collect(1:alpm.Nbran)],
                                             membscores, 
                                             membweights,
                                             returnperiod_base
                                            )
    return ense,scrd
end

function compute_membscore_softmax(sibling_membscores::Vector{Vector{NFr}}, inversetemp::NFr) where NFr<:Real
    tilted_membscore_terms = map(membscore->inversetemp*membscore[end], sibling_membscores)
    return softmax(tilted_membscore_terms)
end

function set_next_split(rule::ExponentialTilt, ense::Ensemble, scrd::DiffusionMonteCarloScorecard{NFr}, alpm::DiffusionMonteCarloParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    if isempty(scrd.parentqueue)
        # sample however many parents are needed per generation, with weights given by softmax
        Ngen = length(scrd.membs_by_gen)
        membs_leaf = scrd.membs_by_gen[Ngen]
        membweights_leaf = scrd.membweights[membs_leaf] 
        split_probs = compute_membscore_softmax(scrd.membscores[membs_leaf], alpm.branalpm.nextsplitrule.inversetemp) #softmax(rule.inversetemp.*scrd.membscores[membs_leaf])
        membweights_leaf ./= sum(membweights_leaf)
        probs_cum = cumsum(split_probs)
        Us = Random.rand(scrd.rng, NFr, alpm.Nbran)
        for i = 1:alpm.Nbran
            leaf = searchsortedfirst(probs_cum, Us[i])
            DaSt.enqueue!(
                          scrd.parentqueue, 
                          (membs_leaf[leaf], scrd.membweights[membs_leaf[leaf]]/split_probs[leaf]),
                         )
        end
        @infiltrate
    end
    parentmemb,childweight = DaSt.dequeue!(scrd.parentqueue)
    fdic_parent = ense.memblist[parentmemb].fdic
    sime_split = get_sime_term(fdic_parent) 
    # Reweight only the trajectoreies of this generation so far 
    return (; parentmemb,sime_split,childweight)
end

function extend_ensemble!(ense::Ensemble, scrd::DiffusionMonteCarloScorecard{NFr}, alpm::DiffusionMonteCarloParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    (; parentmemb,sime_split,childweight) = set_next_split(alpm.branalpm.nextsplitrule, ense, scrd, alpm, phpm)
    @infiltrate
    fdic = build_fdic(ense, scrd, alpm, phpm, parentmemb, sime_split)
    @infiltrate
    evolve_algo_state!(ense, scrd, fdic, alpm, phpm, childweight; parentmemb)
end

function evolve_algo_state!(ense::Ensemble, scrd::DiffusionMonteCarloScorecard{NFr}, fdic::AbstractMemberFDIC, alpm::DiffusionMonteCarloParams{NFr}, phpm::AbstractPhysicsParams{NFr}, childweight::NFr; parentmemb::Int64) where NFr<:Real
    home_bran = scrd.bran_by_memb[parentmemb]
    branense,_ = get_subensemble(ense, scrd.membs_by_bran[home_bran])
    branscrd = scrd.branscrds[home_bran]
    evolve_algo_state!(branense, scrd.branscrds[home_bran], fdic, alpm.branalpm, phpm.branphpm; parentmemb=scrd.branrank_by_memb[parentmemb])

    add_member!(ense, EnsembleMember(fdic, get_sime_init(fdic), get_duration(fdic)); parentmemb)
    childmemb = size(ense)
    push!(scrd.bran_by_memb, home_bran)
    push!(scrd.membs_by_bran[home_bran], size(ense))
    branrank = size(branscrd)
    push!(scrd.branrank_by_memb, branrank)
    # to evaluate score, need to assemble all the ancestors' qois 

    qoinames = alpm.branalpm.qoinames
    qoi_lineages = (; (qoiname=>DaSt.Stack{Array{NFr}}() for qoiname=qoinames)...)
    ancs = [childmemb]
    while length(ancs) == 1
        ancqois = get_membqois(scrd.branrank_by_memb[ancs[]], branscrd)
        for qoiname = qoinames
            push!(qoi_lineages[qoiname], ancqois[qoiname])
        end
        ancs = Graphs.inneighbors(ense.famtree, ancs[])
    end
    @infiltrate
    qois_lineage = (; (qoiname=>reduce(catclip, qoi_lineages[qoiname]) for qoiname=qoinames)...)
    push!(scrd.membscores, compute_membscore(qois_lineage, alpm, phpm))
    childgen = scrd.gen_by_memb[parentmemb] + 1
    push!(scrd.gen_by_memb,childgen)
    if length(scrd.membs_by_gen) < childgen
        push!(scrd.membs_by_gen, [childmemb])
    else
        push!(scrd.membs_by_gen[childgen], childmemb)
    end
    
    push!(scrd.membweights, childweight)
end

#=
=#
