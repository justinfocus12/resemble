# A collection of Boostings, with a to-be-implemented rule of which tree and which leaf to split next (note that splitting a leaf spawns a new tree) 
# - should be flexible enough to allow Bayesian optimization
#
function build_fdic(ense, scrd, alpm, phpm, parentmemb, sime_split) end
function get_branfdic(fdic::AbstractMemberFDIC) end 
function get_branphpm(phpm::AbstractPhysicsParams) end 
function compute_membscore(membqois::NamedTuple{qoinames,NTuple{Nqoi,Array{NFr}}}, phpm::AbstractPhysicsParams) where {Nqoi,NFr} end
function initialize_scorelevels!(scrd, phpm) end

Base.@kwdef struct MultilevelSplittingParams{NFr<:Real} <: AbstractAlgoParams
    branalpm::BranchingParams{NFr}
end
function slug(alpm::MultilevelSplittingParams{NFr}) where NFr<:Real
    return "Multilevel"*slug(alpm.branalpm)
end

Base.@kwdef struct MultilevelSplittingScorecard{NFr<:Real} <: AbstractScorecard{NFr}
    # Same structure as BranchingScorecard, but each field gets concatenated 
    # convenience arrays to track tree structure 
    branscrds::Vector{BranchingScorecard{NFr}} where Nanc
    rng::AbstractRNG = MersenneTwister(914)
    membbrans::Vector{Int64} = [] # which Branching each member belongs to 
    membscores::Vector{NFr} = [] #
    membweights::Vector{NFr} = []
    levelfluxes::Vector{NFr} 
    scorelevels::NTuple{Nlev,NFr} where Nlev
end
function initialize_ensemble(
        scrds_init::Vector{MultilevelSplittingScorecard{NFr}},
        fdics_root::Vector{AbstractMemberFDIC}, 
        alpm::MultilevelSplittingParams{NFr}, 
        phpm::AbstractPhysicsParams{NFr}
        ;
        rngseed::Int64,
        scorelevels::Ornt{Vector{NFr}} = nothing,
        Nscorelevels::Int64 = 7, # only relevant is scoreleveis is nothing
    ) where NFr<:Real
    Nbran = length(scrds_init)
    branenses,branscrds = zip(map(ibran->initialize_ensemble(scrds_init[ibran], fdics_root[ibran], alpm.branalpm, phpm.branphpm), 1:Nbran)...)
    membscores = map(
                     branscrd->compute_membscore(
                                                 (; (qoiname=>branscrd.qois[qoiname][memb] for qoiname=alpm.branalpm.qoinames)...)
                                                ),
                     branscrds
                    )
    membweights = ones(NFr, Nbran)
    levelfluxes = map(scorelevel=>sum(membweights .* (membscores .> scorelevel)), scorelevels)
    ense = reduce(cat, branenses...)
    scrd = MultilevelSplittingScorecard(; 
                                        branscrds, 
                                        membscores, membweights, scorelevels, levelfluxes) 
    ancestormemb = 1
    membscore = compute_membscore((; (qoiname=>branscrd.qois[qoiname][ancestormemb] for qoiname=qoinames)...))
    push!(scrd.membscores, membscore)
    push!(scrd.membweights, 1.0)
    initialize_scorelevels!(scrd, alpm, phpm)
    compute_fluxes!(scrd)
end

function compute_fluxes!(scrd::MultilevelSplittingScorecard{NFr})
    for (ilevel,scorelevel) in enumerate(scorelevels)
        scrd.levelfluxes[ilevel] = sum(scrd.membweights .* (scrd.membscores > level))/sum(scrd.membweights)
    end
end



function extend_ensemble!(ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    # the decision is based only on one tree, but when there are multiple trees growing in parallel, the "grower" decides which tree to grow next 
    parentmemb = ddd
    sime_split = ddd
    new_member_info = build_fdic(ense, scrd, alpm, phpm, parentmemb, sime_split)
    (; parentmemb) = new_member_info
    if isnothing(parentmemb) # the subroutine has decided to launch a new branching (not implemented in any of our own examples yet) 
        (; fdic_root,branalpm) = new_member_info
        branense_root,branscrd_root = initialize_ensemble(get_branfdic(fdic_root),branalpm)
        append!(ense, branense_root)
        push!(scrd,branscrd_root,ense,alpm)
        return
    end
    (; fdic) = new_member_info
    evolve_algo_state!(ense, scrd, fdic, alpm, phpm; parentmemb)
end

function evolve_algo_state!(ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, fdic::AbstractMemberFDIC, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}; parentmemb::Int64) where NFr<:Real
    # ---------- the main computation happens here ---------
    home_bran = scrd.bran_by_memb[parentmemb]
    evolve_algo_state!(ense, scrd.branscrds[home_bran], fdic.branfdic, alpm.branalpm, phpm.branphpm; parentmemb)
    push!(scrd.bran_by_memb, home_bran)
    push!(scrd.branrank_by_memb, get_bransize(scrd.branscrds[home_bran]))
end

# --------------- analysis -------------
function get_target_qoisnaps(ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, qoiname_oft::Symbol, isnaps_of_interest::Ornt{Vector{Int64}}=nothing) where NFr<:Real
    qois_at_target = [zeros(NFr, get_bransize(branscrd)) for branscrd=scrd.branscrds]
    for (bran,branscrd) in enumerate(scrd.branscrds)
        for (branmemb,memb) in enumerate(get_membs_by_bran(bran,scrd))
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

