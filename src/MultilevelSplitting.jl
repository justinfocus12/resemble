# A collection of Boostings, with a to-be-implemented rule of which tree and which leaf to split next (note that splitting a leaf spawns a new tree) 
# - should be flexible enough to allow Bayesian optimization
struct UniformFluxesUnweighted <: AbstractNextSplitRule end
#
function get_branfdic(fdic::AbstractMemberFDIC) end 
function get_branphpm(phpm::AbstractPhysicsParams) end 

Base.@kwdef struct MultilevelSplittingParams{NFr<:Real} <: AbstractAlgoParams
    branalpm::BranchingParams{NFr}
end
function slug(alpm::MultilevelSplittingParams{NFr}) where NFr<:Real
    return "Multilevel"*slug(alpm.branalpm)
end

function compute_membscore(branmemb::Int64, branscrd::BranchingScorecard, ense::Ensemble, alpm::MultilevelSplittingParams, phpm::AbstractPhysicsParams) end #membqois::NamedTuple{qoinames,NTuple{Nqoi,Array{NFr}}}, phpm::AbstractPhysicsParams) where {Nqoi,NFr} end


Base.@kwdef struct MultilevelSplittingScorecard{NFr<:Real} <: AbstractScorecard{NFr}
    # Same structure as BranchingScorecard, but each field gets concatenated 
    # convenience arrays to track tree structure 
    rng::Random.AbstractRNG = Random.MersenneTwister(914)
    branscrds::Vector{BranchingScorecard{NFr}} 
    levelfluxes::Vector{NFr} 
    scorelevels::Vector{NFr}
    scorelevel_base::NFr
    returnperiod_base::NFr
    bran_by_memb::Vector{Int64} = [] # which Branching each member belongs to 
    membs_by_bran::Vector{Vector{Int64}} = []
    branrank_by_memb::Vector{Int64} = [] # get a member's address within its branch 
    membscores::Vector{Vector{NFr}} = [] #
    membscore_peaks::Vector{NFr} = []
    membweights::Vector{NFr} = []
    # info for deciding where to split next 
end
function fullsize(scrd::MultilevelSplittingScorecard{NFr}) where NFr<:Real
    return sum(fullsize.(scrd.branscrds))
end
function initialize_ensemble(
        branscrds_init::Vector{BranchingScorecard{NFr}},
        fdics_root::Vector{<:AbstractMemberFDIC}, 
        alpm::MultilevelSplittingParams{NFr}, 
        phpm::AbstractPhysicsParams{NFr},
        ;
        scorelevel_base::NFr,
        returnperiod_base::NFr,
        rngseed::Int64,
        scorelevels_overbase::Ornt{Vector{NFr}} = nothing,
        Nscorelevels::Int64 = 7, # only relevant is scoreleveis is nothing
    ) where NFr<:Real
    Nbran = length(branscrds_init)
    z = zip(map(ibran->initialize_ensemble(branscrds_init[ibran], fdics_root[ibran], alpm.branalpm, phpm.branphpm), 1:Nbran)...)
    branenses,branscrds  = z
    membscores = map(ibran->compute_membscore(1, branscrds[ibran], branenses[ibran], alpm, phpm), 1:Nbran)
    membscore_peaks = map(maximum, membscores)
    membweights = ones(NFr, Nbran)
    if isnothing(scorelevels_overbase)
        scoremin,scoremax = extrema(membscore_peaks)
        @assert scoremin > scorelevel_base
        scorelevels_overbase = NFr.(collect(range(
                                                  max(scorelevel_base, 1.05*scoremin-0.05*scoremax), 
                                                  1.05*scoremax-0.05*scoremin; 
                                                  length=Nscorelevels+1
                                                 )[2:end]
                                           )
                                   )
    else
        @assert scorelevels_overbase[1] > scorelevel_base
    end
    scorelevels = vcat(scorelevel_base, scorelevels_overbase)

    levelfluxes = zeros(NFr,length(scorelevels))
    ense = reduce(cat, branenses)
    # TODO need to pass arguments more pedantically, understand the rules of constructing kwdef structs
    rng = Random.MersenneTwister(rngseed)
    scrd = MultilevelSplittingScorecard(; 
                                        rng,
                                        branscrds=[branscrds...], 
                                        levelfluxes,
                                        scorelevels,
                                        scorelevel_base,
                                        returnperiod_base,
                                        bran_by_memb=collect(1:Nbran), 
                                        membs_by_bran = map(bran->[bran], 1:Nbran),
                                        branrank_by_memb = ones(Int64, Nbran),
                                        membscores, 
                                        membscore_peaks, 
                                        membweights,
                                       )
    compute_fluxes!(scrd)
    return ense,scrd
end

function compute_fluxes!(scrd::MultilevelSplittingScorecard{NFr}) where NFr<:Real
    for (ilevel,scorelevel) in enumerate(scrd.scorelevels)
        scrd.levelfluxes[ilevel] = sum(scrd.membweights .* (scrd.membscore_peaks .> scorelevel))
    end
end

function get_sime_upcross(threshold::NFr, memb::Int64, scrd::MultilevelSplittingScorecard{NFr}, ense::Ensemble) where NFr<:Real
    score = scrd.membscores[memb]
    simes = membsimes(memb, ense)
    return simes[findfirst(>(threshold), score)]
end

function set_next_split(rule::UniformFluxesUnweighted, ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    fluxes_unweighted = sum(scrd.membscore_peaks .> scrd.scorelevels'; dims=1)[1,:]
    ilev_target = argmin(diff(fluxes_unweighted)) + 1
    ilev_base = ilev_target - 1
    threshold = scrd.scorelevels[ilev_base]
    candidate_parents = findall(>(threshold), scrd.membscore_peaks)
    cumsum_weights = cumsum(scrd.membweights[candidate_parents])
    U = rand(scrd.rng, NFr)*cumsum_weights[end]
    parentmemb = candidate_parents[searchsortedfirst(cumsum_weights, U)]
    sime_split = get_sime_upcross(threshold, parentmemb, scrd, ense)
    weightsum_old = cumsum_weights[end]
    new_weights = vcat(scrd.membweights, scrd.membweights[parentmemb])
    new_weights .*= (weightsum_old / sum(new_weights))
    return (; parentmemb,sime_split,new_weights)
end

function extend_ensemble!(ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    parentmemb,sime_split,new_weights = set_next_split(alpm.branalpm.nextsplitrule, ense, scrd, alpm, phpm)
    fdic = build_fdic(ense, scrd, alpm, phpm, parentmemb, sime_split)
    evolve_algo_state!(ense, scrd, fdic, alpm, phpm, new_weights; parentmemb)
end

function evolve_algo_state!(ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, fdic::AbstractMemberFDIC, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}, new_weights::Vector{NFr}; parentmemb::Int64) where NFr<:Real
    # ---------- the main computation happens here ---------
    home_bran = scrd.bran_by_memb[parentmemb]
    branense, = get_subensemble(ense, scrd.membs_by_bran[home_bran])
    evolve_algo_state!(branense, scrd.branscrds[home_bran], fdic.branfdic, alpm.branalpm, phpm.branphpm; parentmemb=scrd.branrank_by_memb[parentmemb])
    add_member!(ense, EnsembleMember(fdic, get_sime_init(fdic), get_duration(fdic)); parentmemb)
    push!(scrd.bran_by_memb, home_bran)
    push!(scrd.membs_by_bran[home_bran], size(ense))
    branrank = size(scrd.branscrds[home_bran])
    push!(scrd.branrank_by_memb, branrank)
    push!(scrd.membscores, compute_membscore(branrank, scrd.branscrds[home_bran], branense, alpm, phpm))
    push!(scrd.membscore_peaks, maximum(scrd.membscores[end]))
    scrd.membweights .= new_weights[1:end-1]
    push!(scrd.membweights, new_weights[end])
end

# --------------- analysis -------------
function get_target_qoisnaps(ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, qoiname_oft::Symbol, isnaps_of_interest::Ornt{Vector{Int64}}=nothing) where NFr<:Real
    qois_at_target = [zeros(NFr, size(branscrd)) for branscrd=scrd.branscrds]
    for (bran,branscrd) in enumerate(scrd.branscrds)
        for (branmemb,memb) in enumerate(scrd.membs_by_bran[bran])
            isnap = isnothing(isnaps_of_interest) ? branscrd.sime_target - get_sime_init(ense.memblist[memb].fdic) + 1 : isnaps_of_interest[memb]
            qois_at_target[bran][branmemb] = branscrd.qois[qoiname_oft][branmemb][isnap]
        end
    end
    return qois_at_target
end

function compute_plot_tailstats(
        ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, 
        ; 
        qoilabel::String, figlabel::String, statsfile::String, figfile::String, 
        tailstats_ref=nothing, recompute::Bool=true, replot::Bool=true, dtofds::Function=identity,
    ) where NFr<:Real
    if recompute
        ccdfcond_emp_unweighted = CCDF_empirical(scrd.membscores) # unweighted
        tailstats_ms = TailStatistics(scrd.returnperiod_base, NFr(alpm.horizon), ccdfcond_emp_unweighted)
        jldopen(statsfile,"w") do f
            f["tailstats_ms_unweighted"] = tailstats_ms_unweighted
        end
    end
    if replot
        tailstats_ms_unweighted = jldopen(statsfile,"r") do f
            f["tailstats_ms_unweighted"]
        end

        fig = Figure(size=(450,100*Nast))
        lout = fig[1,1] = GridLayout()
        thmax = theme_ax()
        ax = Axis(lout[1,1]; xlabel="Return period", ylabel="Return level", xscale=log10)

        scatter!(ax, dtofds(tailstats_ms_unweighted.retpers), tailstats_ms_unweighted.ccdfcond.levels; color=:red, label="MS")
        if !isnothing(tailstats_ref)
            scatter!(ax, dtofds(tailstats_ref.retpers), tailstats_ms.ccdfcond.levels; color=:black, label="DS", linestyle=(:dash,:dense))
        end
        leg = Legend(lout[1,2], ax)
        colsize!(lout, 1, Relative(5/6))
        save(figfile,fig)
    end
end



function plot_qoi_spaghetti!(
        ax::Axis,
        ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, qoiname::Symbol
        ;
        bran::Int64,
        tofs::Function, # time as a function of sime 
        dtofds::Function, # time as a function of sime 
    ) where NFr<:Real
    membs = findall(==(bran),scrd.bran_by_memb)
    branense,vmap = get_subensemble(ense,membs)
    branscrd = scrd.branscrds[bran]
    plot_qoi_spaghetti!(ax, branense, branscrd, alpm.branalpm, qoiname,; tofs, dtofds)
end

