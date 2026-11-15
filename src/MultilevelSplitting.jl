# A collection of Boostings, with a to-be-implemented rule of which tree and which leaf to split next (note that splitting a leaf spawns a new tree) 
# - should be flexible enough to allow Bayesian optimization
struct UniformUnweightedFluxes <: AbstractNextSplitRule end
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
        rngseed::Int64,
        scorelevels::Ornt{Vector{NFr}} = nothing,
        Nscorelevels::Int64 = 7, # only relevant is scoreleveis is nothing
    ) where NFr<:Real
    Nbran = length(branscrds_init)
    z = zip(map(ibran->initialize_ensemble(branscrds_init[ibran], fdics_root[ibran], alpm.branalpm, phpm.branphpm), 1:Nbran)...)
    branenses,branscrds  = z
    membscores = map(ibran->compute_membscore(1, branscrds[ibran], branenses[ibran], alpm, phpm), 1:Nbran)
    membscore_peaks = map(maximum, membscores)
    membweights = ones(NFr, Nbran)
    if isnothing(scorelevels)
        scoremin,scoremax = extrema(membscore_peaks)
        scorelevels = NFr.(collect(range(1.05*scoremin-0.05*scoremax, 1.05*scoremax-0.05*scoremin; length=Nscorelevels)))
    end

    levelfluxes = zeros(NFr,length(scorelevels))
    ense = reduce(cat, branenses)
    # TODO need to pass arguments more pedantically, understand the rules of constructing kwdef structs
    rng = Random.MersenneTwister(rngseed)
    scrd = MultilevelSplittingScorecard(; 
                                        rng,
                                        branscrds=[branscrds...], 
                                        levelfluxes,
                                        scorelevels,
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

function set_next_split(rule::UniformUnweightedFluxes, ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    fluxes_unweighted = sum(scrd.membscore_peaks .> scrd.scorelevels'; dims=1)[1,:]
    ilev_target = argmin(diff(fluxes_unweighted)) + 1
    ilev_base = ilev_target - 1
    threshold = scrd.scorelevels[ilev_base]
    candidate_parents = findall(>(threshold), scrd.membscore_peaks)
    cumsum_weights = cumsum(scrd.membweights[candidate_parents])
    U = rand(scrd.rng, NFr)*cumsum_weights[end]
    parentmemb = searchsortedfirst(cumsum_weights, U)
    sime_split = get_sime_upcross(threshold, parentmemb, scrd, ense)
    return parentmemb,sime_split
end

function extend_ensemble!(ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    which_rule = 1
    bran = scrd.bran_by_memb[parentmemb]
    branense,_ = get_subensemble(ense, scrd.membs_by_bran[bran])
    @infiltrate
    fdic = build_fdic(
                      branense,
                      scrd.branscrds[bran], 
                      alpm.branalpm, 
                      phpm.branphpm, 
                      scrd.branrank_by_memb[parentmemb], 
                      sime_split,
                      size(ense)+1, # global address
                     )
    @infiltrate
    evolve_algo_state!(ense, scrd, fdic, alpm, phpm; parentmemb)
end

function evolve_algo_state!(ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, fdic::AbstractMemberFDIC, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}; parentmemb::Int64) where NFr<:Real
    # ---------- the main computation happens here ---------
    home_bran = scrd.bran_by_memb[parentmemb]
    evolve_algo_state!(ense, scrd.branscrds[home_bran], fdic.branfdic, alpm.branalpm, phpm.branphpm; parentmemb)
    push!(scrd.bran_by_memb, home_bran)
    push!(scrd.membs_by_bran[home_bran], size(ense)+1)
    push!(scrd.branrank_by_memb, get_bransize(scrd.branscrds[home_bran]))
end

# --------------- analysis -------------
function get_target_qoisnaps(ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, qoiname_oft::Symbol, isnaps_of_interest::Ornt{Vector{Int64}}=nothing) where NFr<:Real
    qois_at_target = [zeros(NFr, get_bransize(branscrd)) for branscrd=scrd.branscrds]
    for (bran,branscrd) in enumerate(scrd.branscrds)
        for (branmemb,memb) in enumerate(scrd.membs_by_bran[bran])
            isnap = isnothing(isnaps_of_interest) ? branscrd.sime_target - get_sime_init(ense.memblist[memb].fdic) + 1 : isnaps_of_interest[memb]
            qois_at_target[bran][branmemb] = branscrd.qois[qoiname_oft][branmemb][isnap]
        end
    end
    return qois_at_target
end

function compute_plot_ccdfs(
        ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, qoivals::Vector{Vector{NFr}}; 
        ccdf_ref::Ornt{CCDF}=nothing, dtofds::Function, qoilabel::String, figlabel::String, statsfile::String, figfile::String, recompute::Bool=true, replot::Bool=true
    ) where NFr<:Real
    if recompute
        # need to group by whorl as well as bran
        asts_agg = unique(reduce(vcat, getfield.(scrd.branscrds,:asts)))
        Nbran = get_Nbran(scrd)
        function aggregate_ccdfs_by_ast(ast::Int64)
            membss_at_ast = map(bran->get_membs_by_ast(ast, scrd.branscrds[bran]), 1:Nbran)
            qoivals_at_ast = map(bran->qoivals[bran][membss_at_ast[bran]], 1:Nbran)
            return CCDF_with_errbars_grouped(qoivals_at_ast)
        end
        ccdfs_agg,ccdfs_mid,ccdfs_lo,ccdfs_hi = zip(map(aggregate_ccdfs_by_ast, asts_agg)...)
        jldopen(statsfile,"w") do f
            f["ccdfs_agg"] = ccdfs_agg
            f["ccdfs_mid"] = ccdfs_mid
            f["ccdfs_lo"] = ccdfs_lo
            f["ccdfs_hi"] = ccdfs_hi
            f["asts_agg"] = asts_agg
        end
    end
    if replot
        asts_agg,ccdfs_agg,ccdfs_mid,ccdfs_lo,ccdfs_hi = jldopen(statsfile,"r") do f
            return [f[v] for v=["asts_agg","ccdfs_agg","ccdfs_mid","ccdfs_lo","ccdfs_hi"]]
        end
        Nast = length(asts_agg)
        fig = Figure(size=(450,100*Nast))
        lout = fig[1,1] = GridLayout()
        thmax = theme_ax()
        axs = map(whorl->Axis(lout[whorl,1]; thmax..., xlabel=qoilabel, xlabelvisible=(whorl==Nast), xticklabelsvisible=(whorl==Nast), title=figlabel, titlevisible=(whorl==1), ylabel=@sprintf("𝐴=\n%.2f",dtofds(asts_agg[whorl])), ylabelrotation=0), 1:Nast)
        for (whorl,ax) in enumerate(axs)
            for (ccdf,linestyle) in zip(
                                        getindex.((ccdfs_agg,ccdfs_mid,ccdfs_lo,ccdfs_hi), whorl),
                                        (:solid,((:dash,:dense) for _=1:3)...))
                lines!(ax, ccdf.levels, ccdf.excprobs; color=:firebrick, linestyle)
            end
            if !isnothing(ccdf_ref)
                lines!(ax, ccdf_ref.levels, ccdf_ref.excprobs; color=:black, linestyle=(:dash,:dense), linewidth=2)
            end
        end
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

