# A collection of Boostings, with a to-be-implemented rule of which tree and which leaf to split next (note that splitting a leaf spawns a new tree) 
# - should be flexible enough to allow Bayesian optimization
#
abstract type AbstractNextLimbWhorlRule end # which branching to split next. The word Limb here emphasizes the split is coming off the main line, keeping each Branching's graph depth to 1 
struct UniformLimbsWhorls <: AbstractNextLimbWhorlRule end
struct MultilevelSplitting <: AbstractNextLimbWhorlRule end # TODO put this into a different Algorithm definition, which extends MultilevelSplitting by composition
function build_fdic end
function get_pabrfdic(fdic::AbstractMemberFDIC) end 
function get_pabrphpm(phpm::AbstractPhysicsParams) end 

Base.@kwdef struct MultilevelSplittingParams{NFr<:Real} <: AbstractAlgoParams
    pabralpm::ParallelBranchingParams{NFr}
end
function slug(alpm::MultilevelSplittingParams{NFr}) where NFr<:Real
    return "Multilevel"*slug(alpm.pabralpm)
end

Base.@kwdef struct MultilevelSplittingScorecard{NFr<:Real} <: AbstractScorecard{NFr}
    # Same structure as BranchingScorecard, but each field gets concatenated 
    # convenience arrays to track tree structure 
    pabrscrd::ParallelBranchingScorecard{NFr} 
    scorelevels::Vector{NFr} = []
    scores::Vector{NFr} = [] #
    weights::Vector{NFr} = []
    levelcap::Ref{Int64} = Ref(1) # maximum numer of levels 
    Ndeaths::Ref{Int64} = 1
    Nbirths::Ref{Int64} = 1
end
function fullsize(scrd::MultilevelSplittingScorecard{NFr}) where NFr<:Real; return get_Nlimb(scrd.pabrscrd) + scrd.Nbirths[]*(scrd.levelcap[] - 1); end

function Base.push!(scrd::MultilevelSplittingScorecard{NFr}, limbscrd::BranchingScorecard{NFr}) where NFr<:Real; push!(scrd.pabrscrd.limbscrds, limbscrd); end

function initialize_ensemble(limbfdics_root::NTuple{Nlimb,TFDIC}, pabrscrd_init_root::ParallelBranchingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where {TFDIC<:AbstractMemberFDIC,NFr<:Real,Nlimb}
    ense,pabrscrd = initialize_ensemble(limbfdics_root,tuple(pabrscrd_init_root.limbscrds...), alpm.pabralpm, get_pabrphpm(phpm))
    scrd = MultilevelSplittingScorecard{NFr}(pabrscrd)
    return ense,scrd
end

function grow_capacity!(scrd::MultilevelSplittingScorecard{NFr}, levelcap::Int64, Ndeaths::Int64, Nbirths::Int64) where NFr<:Real
    @assert levelcap >= scrd.levelcap[]
    scrd.levelcap[] = levelcap
    scrd.Ndeaths[] = Ndeaths
    scrd.Nbirths[] = Nbirths
end

# ----- examples of choosing next branch ----
# code that can go inside of "build_fdic"
function set_next_parent_ast(rule::MultilevelSplitting,  ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    Nlimb = get_Nlimb(scrd)
    limb_sizes = map(get_limbsize, scrd.limbscrds)
    limb = argmin(limb_sizes)
    Nast = length(scrd.limbscrds[limb].asts)
    whorl_populations = zeros(Int64, Nast)
    try
        whorl_populations .= map(whorl->length(get_membs_by_whorl_limb(whorl, limb, ense, scrd)), 1:Nast)
    catch err
        error()
    end

    whorl = argmax(scrd.limbscrds[limb].whorlcaps .- whorl_populations)
    return limb,whorl
end
function set_next_limb_whorl(rule::MultilevelSplitting, ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
end

# -----------------------------------------

function extend_ensemble!(ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    new_member_info = build_fdic(ense, scrd, alpm, phpm)
    (; parentmemb) = new_member_info
    if isnothing(parentmemb) # the subroutine has decided to launch a new branching (not implemented in any of our own examples yet) 
        (; fdic_root,limbalpm) = new_member_info
        limbense_root,limbscrd_root = initialize_ensemble(get_limbfdic(fdic_root),limbalpm)
        append!(ense, limbense_root)
        push!(scrd,limbscrd_root,ense,alpm)
        return
    end
    (; fdic) = new_member_info
    evolve_algo_state!(ense, scrd, fdic, alpm, phpm; parentmemb)
end

function evolve_algo_state!(ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, fdic::AbstractMemberFDIC, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}; parentmemb::Int64) where NFr<:Real
    # ---------- the main computation happens here ---------
    home_limb = scrd.limb_by_memb[parentmemb]
    evolve_algo_state!(ense, scrd.limbscrds[home_limb], fdic.limbfdic, alpm.limbalpm, phpm.limbphpm; parentmemb)
    push!(scrd.limb_by_memb, home_limb)
    push!(scrd.limbrank_by_memb, get_limbsize(scrd.limbscrds[home_limb]))
end

# --------------- analysis -------------
function get_target_qoisnaps(ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, qoiname_oft::Symbol, isnaps_of_interest::Ornt{Vector{Int64}}=nothing) where NFr<:Real
    qois_at_target = [zeros(NFr, get_limbsize(limbscrd)) for limbscrd=scrd.limbscrds]
    for (limb,limbscrd) in enumerate(scrd.limbscrds)
        for (limbmemb,memb) in enumerate(get_membs_by_limb(limb,scrd))
            isnap = isnothing(isnaps_of_interest) ? limbscrd.sime_target - get_sime_init(ense.memblist[memb].fdic) + 1 : isnaps_of_interest[memb]
            qois_at_target[limb][limbmemb] = limbscrd.qois[qoiname_oft][limbmemb][isnap]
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
        asts_agg = unique(reduce(vcat, getfield.(scrd.limbscrds,:asts)))
        Nlimb = get_Nlimb(scrd)
        function aggregate_ccdfs_by_ast(ast::Int64)
            membss_at_ast = map(limb->get_membs_by_ast(ast, scrd.limbscrds[limb]), 1:Nlimb)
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
    limbscrd = scrd.limbscrds[limb]
    plot_qoi_spaghetti!(ax, limbense, limbscrd, alpm.limbalpm, qoiname,; tofs, dtofds)
end

