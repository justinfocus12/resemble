# A collection of Boostings, with a to-be-implemented rule of which tree and which leaf to split next (note that splitting a leaf spawns a new tree) 
# - should be flexible enough to allow Bayesian optimization
#
abstract type AbstractNextLimbWhorlRule end # which branching to split next. The word Limb here emphasizes the split is coming off the main line, keeping each Branching's graph depth to 1 
function build_fdic end
function get_branfdic(fdic::AbstractMemberFDIC) end 
function get_branphpm(phpm::AbstractPhysicsParams) end 
function compute_membscore(membqois::NamedTuple{qoinames,NTuple{Nqoi,Array{NFr}}}, phpm::AbstractPhysicsParams) where {Nqoi,NFr} end
function initialize_scorelevels!(scrd, phpm) end

Base.@kwdef struct MultilevelSplittingParams{NFr<:Real} <: AbstractAlgoParams
    branalpm::BranchingParams{NFr}
    qoiname_score::Symbol  # which quantity of interest to score trajectories by. It must be one of the qois from the branching. 
    # Could further parameterize by number of splits per level, but keep it simple for now: just replenish the population 
end
function slug(alpm::MultilevelSplittingParams{NFr}) where NFr<:Real
    return "Multilevel"*slug(alpm.branalpm)
end

Base.@kwdef struct MultilevelSplittingScorecard{NFr<:Real} <: AbstractScorecard{NFr}
    # Same structure as BranchingScorecard, but each field gets concatenated 
    # convenience arrays to track tree structure 
    branscrd::BranchingScorecard{NFr} where Nanc
    membscores::Vector{NFr} = [] #
    membweights::Vector{NFr} = []
    scorelevels::Vector{NFr} = [] 
    levelfluxes::Vector{NFr} = [] 
end
function initialize_ensemble(scrd_init::MultilevelSplittingScorecard{NFr}, fdic_root::AbstractMemberFDIC, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    ense,branscrd = initialize_ensemble(scrd_init.branscrd, fdic_root, alpm.branalpm, phpm.branphpm)
    scrd = MultilevelSplittingScorecard(; branscrd, membscores, membweights, scorelevels, levelfluxes) 
    ancestormemb = 1
    membscore = compute_membscore((; (qoiname=>branscrd.qois[qoiname][ancestormemb] for qoiname=qoinames)...))
    push!(scrd.membscores, membscore)
    push!(scrd.membweights, 1)
    initialize_scorelevels!(scrd, alpm, phpm)
    for (isl,scorelevel) in enumerate(scorelevels)
        push!(levelfluxes, 1.0 * (membscore > scorelevel))
    end
end

function extend_ensemble!(ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    new_member_info = build_fdic(ense, scrd, alpm, phpm)
    (; parentmemb) = new_member_info
    if isnothing(parentmemb) # the subroutine has decided to launch a new branching (not implemented in any of our own examples yet) 
        (; fdic_root,branalpm) = new_member_info
        limbense_root,branscrd_root = initialize_ensemble(get_branfdic(fdic_root),branalpm)
        append!(ense, limbense_root)
        push!(scrd,branscrd_root,ense,alpm)
        return
    end
    (; fdic) = new_member_info
    evolve_algo_state!(ense, scrd, fdic, alpm, phpm; parentmemb)
end

function evolve_algo_state!(ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, fdic::AbstractMemberFDIC, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}; parentmemb::Int64) where NFr<:Real
    # ---------- the main computation happens here ---------
    home_limb = scrd.limb_by_memb[parentmemb]
    evolve_algo_state!(ense, scrd.branscrds[home_limb], fdic.branfdic, alpm.branalpm, phpm.branphpm; parentmemb)
    push!(scrd.limb_by_memb, home_limb)
    push!(scrd.limbrank_by_memb, get_limbsize(scrd.branscrds[home_limb]))
end

# --------------- analysis -------------
function get_target_qoisnaps(ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, qoiname_oft::Symbol, isnaps_of_interest::Ornt{Vector{Int64}}=nothing) where NFr<:Real
    qois_at_target = [zeros(NFr, get_limbsize(branscrd)) for branscrd=scrd.branscrds]
    for (limb,branscrd) in enumerate(scrd.branscrds)
        for (limbmemb,memb) in enumerate(get_membs_by_limb(limb,scrd))
            isnap = isnothing(isnaps_of_interest) ? branscrd.sime_target - get_sime_init(ense.memblist[memb].fdic) + 1 : isnaps_of_interest[memb]
            qois_at_target[limb][limbmemb] = branscrd.qois[qoiname_oft][limbmemb][isnap]
        end
    end
    return qois_at_target
end

function compute_plot_ccdfs(
        ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, qoivals::Vector{Vector{NFr}}; 
        ccdf_ref::Ornt{CCDF}=nothing, dtofds::Function, qoilabel::String, figlabel::String, statsfile::String, figfile::String, recompute::Bool=true, replot::Bool=true
    ) where NFr<:Real
    if recompute
        # need to group by whorl as well as limb
        asts_agg = unique(reduce(vcat, getfield.(scrd.branscrds,:asts)))
        Nlimb = get_Nlimb(scrd)
        function aggregate_ccdfs_by_ast(ast::Int64)
            membss_at_ast = map(limb->get_membs_by_ast(ast, scrd.branscrds[limb]), 1:Nlimb)
            qoivals_at_ast = map(limb->qoivals[limb][membss_at_ast[limb]], 1:Nlimb)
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
        limb::Int64,
        tofs::Function, # time as a function of sime 
        dtofds::Function, # time as a function of sime 
    ) where NFr<:Real
    membs = findall(==(limb),scrd.limb_by_memb)
    limbense,vmap = get_subensemble(ense,membs)
    branscrd = scrd.branscrds[limb]
    plot_qoi_spaghetti!(ax, limbense, branscrd, alpm.branalpm, qoiname,; tofs, dtofds)
end

