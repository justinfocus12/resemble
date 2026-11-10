# A collection of Boostings, with a to-be-implemented rule of which tree and which leaf to split next (note that splitting a leaf spawns a new tree) 
# - should be flexible enough to allow Bayesian optimization
#
abstract type AbstractNextLimbWhorlRule end # which branching to split next. The word Limb here emphasizes the split is coming off the main line, keeping each Branching's graph depth to 1 
struct UniformLimbsWhorls <: AbstractNextLimbWhorlRule end
struct MultilevelSplitting <: AbstractNextLimbWhorlRule end # TODO put this into a different Algorithm definition, which extends ParallelBranching by composition
function build_fdic end
function get_limbfdic(fdic::AbstractMemberFDIC) end 
function get_limbphpm(phpm::AbstractPhysicsParams) end 

Base.@kwdef struct ParallelBranchingParams{NFr<:Real} <: AbstractAlgoParams
    limbalpm::BranchingParams{NFr}
end
function slug(alpm::ParallelBranchingParams{NFr}) where NFr<:Real
    return "Parallel"*slug(alpm.limbalpm)
end

Base.@kwdef struct ParallelBranchingScorecard{NFr<:Real} <: AbstractScorecard{NFr}
    # Same structure as BranchingScorecard, but each field gets concatenated 
    # convenience arrays to track tree structure 
    limbscrds::Vector{BranchingScorecard{NFr}} = []
    limb_by_memb::Vector{Int64} = [] # each trunk is associated with a different ParallelBranching instance 
    limbrank_by_memb::Vector{Int64} = [] # global-to-local address 
end
function fullsize(scrd::ParallelBranchingScorecard{NFr}) where NFr<:Real; return sum(fullsize, scrd.limbscrds); end
function get_Nlimb(scrd::ParallelBranchingScorecard{NFr}) where NFr<:Real; return length(scrd.limbscrds); end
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
    push!(scrd.limbrank_by_memb, 1)
    push!(scrd.limbscrds, limbscrd)
end


function initialize_ensemble(limbfdics_root::NTuple{Nlimb,TFDIC}, limbscrds_init_root::NTuple{Nlimb,BranchingScorecard{NFr}}, alpm::ParallelBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where {TFDIC<:AbstractMemberFDIC,NFr<:Real,Nlimb}
    limb_by_memb = Vector{Int64}([])
    scrd = ParallelBranchingScorecard{NFr}()
    enses = Vector{Ensemble}([])
    for i_root = 1:Nlimb
        limbense_root,limbscrd_root = initialize_ensemble(limbscrds_init_root[i_root], limbfdics_root[i_root], alpm.limbalpm, get_limbphpm(phpm))
        push!(enses, limbense_root)
        push!(scrd, limbscrd_root)
    end
    ense = reduce(cat, enses)
    return ense,scrd
end

function grow_capacity!(scrd::ParallelBranchingScorecard{NFr}, whorlcaps::Vector{Int64}, asts::Vector{Int64}) where NFr<:Real
    for limbscrd = scrd.limbscrds
        grow_capacity!(limbscrd, whorlcaps, asts)
    end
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
        error()
    end

    whorl = argmax(scrd.limbscrds[limb].whorlcaps .- whorl_populations)
    return limb,whorl
end
function set_next_limb_whorl(rule::MultilevelSplitting, ense::Ensemble, scrd::ParallelBranchingScorecard{NFr}, alpm::ParallelBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
end

# -----------------------------------------

function extend_ensemble!(ense::Ensemble, scrd::ParallelBranchingScorecard{NFr}, alpm::ParallelBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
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

function evolve_algo_state!(ense::Ensemble, scrd::ParallelBranchingScorecard{NFr}, fdic::AbstractMemberFDIC, alpm::ParallelBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}; parentmemb::Int64) where NFr<:Real
    # ---------- the main computation happens here ---------
    home_limb = scrd.limb_by_memb[parentmemb]
    evolve_algo_state!(ense, scrd.limbscrds[home_limb], get_limbfdic(fdic), alpm.limbalpm, get_limbphpm(phpm); parentmemb)
    push!(scrd.limb_by_memb, home_limb)
    push!(scrd.limbrank_by_memb, get_limbsize(scrd.limbscrds[home_limb]))
end

# --------------- analysis -------------
function get_target_qoisnaps(ense::Ensemble, scrd::ParallelBranchingScorecard{NFr}, qoiname_oft::Symbol, isnaps_of_interest::Ornt{Vector{Int64}}=nothing) where NFr<:Real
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
        ense::Ensemble, scrd::ParallelBranchingScorecard{NFr}, alpm::ParallelBranchingParams{NFr}, qoivals::Vector{Vector{NFr}}; 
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
        ense::Ensemble, scrd::ParallelBranchingScorecard{NFr}, alpm::ParallelBranchingParams{NFr}, qoiname::Symbol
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

