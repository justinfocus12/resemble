function get_pert_split(::AbstractMemberFDIC) end
function get_sime_split(::AbstractMemberFDIC) end # time of FIRST split relative to parent. For simple branching off of one main trunk, there is one and only parent for everybody 

abstract type AbstractNextSplitRule end
struct UniformWhorls <: AbstractNextSplitRule end
struct RandomSplitSameDuration <: AbstractNextSplitRule end
struct RandomSplitSameTerm <: AbstractNextSplitRule end
struct BinaryTree <: AbstractNextSplitRule end
struct LargestIntegral <: AbstractNextSplitRule end

Base.@kwdef struct BranchingParams{NFr<:Real} <: AbstractAlgoParams
    # ----------- meant to be constant ----------
    nextsplitrule::AbstractNextSplitRule
    qoinames::NTuple{Nqoi,Symbol} where Nqoi
    # TODO expose more of the AST-choosing logic by including ASTRule as a field 
end

function slug(alpm::BranchingParams)
    s = @sprintf("Branching_nsr%s", nameof(typeof(alpm.nextsplitrule)))
    return s
end

Base.@kwdef struct BranchingScorecard{NFr<:Real} <: AbstractScorecard{NFr}
    rng::Random.AbstractRNG = Random.MersenneTwister(5587)
    qois::NamedTuple{qoinames,NTuple{Nqoi,Vector{Array{NFr}}}} where {qoinames,Nqoi} # (quantity of interest, ensemble member, sime)
    sime_root::Int64 # when the "trunk" begins. GCMs will likely launch from a common restart placed at sime_root. 
    simes_split::Vector{Int64} = [] # refers to the last time when a trajectory leaves its parent. There is only one sime_split for a given member. Not all perturbations are splits, because a child could be copying its parents. 
    perts_split::Vector{Array{NFr}} = []
    # convenience arrays to track tree structure 
    sibling_ranks::Vector{Int64} = [] # each member's seniority within its own whorl
    parent_by_memb::Vector{Int64} = [] # which whorl each member branches from. 
    Nleaf_limit::Ref{Int64} = Ref(1)
end
function build_fdic(
        ense::Ensemble,
        scrd::BranchingScorecard{NFr},
        alpm::BranchingParams{NFr},
        phpm::AbstractPhysicsParams{NFr},
        parentmemb::Int64,
        sime_split::Int64,
        sime_term::Int64,
        global_address::Int64,
        fdic_parent::AbstractMemberFDIC,
    ) where NFr<:Real
    error("No implementtion exists for parameter phpm of type $(typeof(phpm))")
end
function Base.size(scrd::BranchingScorecard); return length(scrd.simes_split); end
function BranchingScorecard(alpm::BranchingParams{NFr}; sime_root::Int64) where NFr<:Real
    qois = (; (qn=>Vector{Array{NFr}}([]) for qn=alpm.qoinames)...)
    return BranchingScorecard{NFr}(; qois, sime_root)
end
function slug(scrd::BranchingScorecard)
    s = @sprintf("srt%d", scrd.sime_root)
end

function fullsize(scrd::BranchingScorecard{NFr}) where NFr<:Real
    return 1 + scrd.Nleaf_limit[]
end
function grow_capacity!(scrd::BranchingScorecard{NFr}, Nleaf_limit::Int64) where NFr<:Real #whorlcaps::Vector{Int64}, asts::Vector{Int64}) where NFr<:Real
    @assert Nleaf_limit >= scrd.Nleaf_limit[]
    scrd.Nleaf_limit[] = Nleaf_limit
end

function get_membs_by_whorl(parentmemb::Int64, split_sime::Int64, ense::Ensemble, scrd::BranchingScorecard)
    children = Graphs.outneighbors(ense.famtree,parentmemb) 
    membs = children[findall(==(split_sime), scrd.simes_split[children])]
    return membs
end

function get_membqois(memb::Int64, scrd::BranchingScorecard{NFr}) where NFr<:Real
    return (; (qoiname=>scrd.qois[qoiname][memb] for qoiname=keys(scrd.qois))...)
end

function initialize_ensemble(scrd_init::BranchingScorecard{NFr}, fdic_root::AbstractMemberFDIC, alpm::BranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    # fdic_root must have an initial time at least Nsnap_asts[end] before the event. 
    @assert get_sime_init(fdic_root) == scrd_init.sime_root
    ense = Ensemble()
    scrd = deepcopy(scrd_init) 
    evolve_algo_state!(ense, scrd, fdic_root, alpm, phpm; parentmemb=nothing) 
    return ense, scrd
end

function extend_ensemble!(ense::Ensemble, scrd::BranchingScorecard{NFr}, alpm::BranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    # Allow the application code to either replicate part of trunk, or start afresh
    @assert size(ense)>0
    parentmemb,sime_split,sime_term= set_next_split(alpm.nextsplitrule, ense, scrd, alpm, phpm)
    global_address = size(ense) + 1
    fdic = build_fdic(ense, scrd, alpm, phpm, parentmemb, sime_split, sime_term, global_address, ense.memblist[parentmemb].fdic)
    evolve_algo_state!(ense, scrd, fdic, alpm, phpm; parentmemb)
end

function evolve_algo_state!(ense::Ensemble, scrd::BranchingScorecard{NFr}, fdic::AbstractMemberFDIC, alpm::BranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}; parentmemb::Ornt{Int64}) where NFr<:Real
    # ---------- the main computation happens here ---------
    qois = integrate_and_observe(phpm, fdic, alpm) 
    # ------------------------------------------------------
    for qoiname = alpm.qoinames
        push!(scrd.qois[qoiname], qois[qoiname])
    end
    push!(scrd.perts_split, get_pert_split(fdic))
    push!(scrd.simes_split, get_sime_split(fdic))
    whorl_size = isnothing(parentmemb) ? 0 : length(get_membs_by_whorl(parentmemb, get_sime_split(fdic), ense, scrd))
    push!(scrd.sibling_ranks, whorl_size+1)
    if !isnothing(parentmemb); push!(scrd.parent_by_memb, parentmemb); end
    add_member!(ense, EnsembleMember(fdic, get_sime_init(fdic), get_duration(fdic)); parentmemb)
end

# -------- Common ways the next AST might be chosen --------
# TODO make multiple dispatches of a single function, set_next_whorl, and dispatch on a "rule" type where UniformCapaticity will be one subtype 
function set_next_split(rule::RandomSplitSameTerm, ense::Ensemble, scrd::BranchingScorecard{NFr}, alpm::BranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    # TODO consider changing to a QMC over possible ASTs 
    parentmemb = rand(scrd.rng, 1:size(ense))
    fdic_parent = ense.memblist[parentmemb].fdic
    sime_split = rand(scrd.rng, get_sime_init(fdic_parent):get_sime_term(fdic_parent)-1) 
    sime_term = get_sime_term(fdic_parent)
    return (; parentmemb,sime_split,sime_term)
end
function set_next_split(rule::RandomSplitSameDuration, ense::Ensemble, scrd::BranchingScorecard{NFr}, alpm::BranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    # TODO consider changing to a QMC over possible ASTs 
    parentmemb = rand(scrd.rng, 1:size(ense))
    fdic_parent = ense.memblist[parentmemb].fdic
    sime_split = rand(scrd.rng, get_sime_init(fdic_parent):get_sime_term(fdic_parent)) #scrd.sime_root + rand(scrd.rng, 0:alpm.horizon-1)
    sime_term = sime_split + get_duration(fdic_parent) 
    return (; parentmemb,sime_split,sime_term)
end
function set_next_split(rule::BinaryTree, ense::Ensemble, scrd::BranchingScorecard{NFr}, alpm::BranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    Nmemb = size(ense)
    depth = floor(Int64,log2(Nmemb))
    width = 2^depth
    parentmemb = Nmemb - width + 1
    sime_split = get_sime_term(parentmemb, ense)
    duration = get_duration(parentmemb, ense) 
    sime_term = sime_split + duration
    return (; parentmemb, sime_split, sime_term)
end
function set_next_split(rule::LargestIntegral, ense::Ensemble, scrd::BranchingScorecard{NFr}, alpm::BranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    Nmemb = size(ense)
    depth = Nmemb + 1
    qoi_integrals = map(memb->mean(scrd.qois[qoiname][memb]), 1:Nmemb)
    parentmemb = argmax(qoi_integrals)
    sime_split = round(Int64, (scrd.simes_split[parentmemb] + get_sime_term(parentmemb,ense))/2)
    return (; parentmemb, sime_split)
end
# -----------------------------------------------------------
# ----------- Post-analysis ------------

function load_qoi(ense::Ensemble, scrd::BranchingScorecard{NFr}, qoiname::Symbol) where NFr<:Real
    return map(m->scrd.qois[qoiname][m], 1:size(ense))
end

#=
function ploti_qoi_spaghetti(
        ense::Ensemble, scrd::BranchingScorecard{NFr}, alpm::BranchingParams{NFr}, qoiname::Symbol;
        figfile::String,
        figlabel::String="",
        qoilabel::String="",
        tofs::Function=identity, # time as a function of sime 
        dtofds::Function=identity, # time as a function of sime 
    ) where NFr<:Real
    thmax = theme_ax()
    thmleg = theme_legend()
    fig = Figure(size=(700,300))
    lout = fig[1,1] = GridLayout()
    ax = Axis(lout[1,1]; thmax..., xscale=identity, xlabel="𝑡", title=figlabel)
    ploti_qoi_spaghetti!(ax, ense, scrd, alpm, qoiname, tofs, dtodfs)
    leg = Legend(lout[1,2], ax, qoilabel; thmleg...)
    save(joinpath(plotdir,"spaghetti_$(qoiname).png"), fig)
end

=#

function plot_qoi_spaghetti!(
        ax::Axis,
        ense::Ensemble, 
        scrd::BranchingScorecard{NFr}, 
        alpm::BranchingParams{NFr}
        ;
        qoispec::Union{Symbol,Function,Vector{Vector{NFr}}},
        tofs::Function=identity, # time as a function of sime 
        dtofds::Function=identity, # time as a function of sime 
        qoi_transform::Function=identity,
        uniformcolargs=nothing,
    ) where NFr<:Real
    Nmemb = size(ense)
    tsnapss = collect(map(memb->tofs.(load_sime(memb, ense)), 1:Nmemb))
    for memb = vcat(2:size(ense), 1)
        it1 = scrd.simes_split[memb] - get_sime_init(ense.memblist[memb].fdic) + 1
        colargs = something(uniformcolargs, (; color=memb, colormap=:rainbow, colorrange=(1,Nmemb)))
        linargs = (;  linestyle=(memb==1 ? (:dash,:dense) : :solid))
                  
        labelargs = memb==1 ? (; label="ctrl") : (;)
        membqoi = (
                   isa(qoispec, Symbol) ?  scrd.qois[qoispec][memb] : 
                   isa(qoispec, Function) ? qoispec(get_membqois(memb, scrd)) : 
                   isa(qoispec, Vector{Vector{NFr}} where NFr<:Real) ? qoispec[memb] :
                   error()
                  )
        try
            lines!(ax,tsnapss[memb][it1:end], qoi_transform(membqoi)[it1:end]; colargs..., linargs..., labelargs...)
        catch err
            @infiltrate
            print(err)
            error()
        end
        vlines!(ax, tsnapss[memb][it1]; linargs..., colargs...)
    end
end

function compute_plot_stats(
        qoi::Vector{NFr},
		ense::Ensemble,
		scrd::BranchingScorecard{NFr},
		phpm::AbstractPhysicsParams{NFr},
		alpm::BranchingParams{NFr},
        ; 
        qoi_gradients::Ornt{Matrix{NFr}}=nothing,
        pert_cov::Ornt{Matrix{NFr}}=nothing, # assumed input distribution 
        statsfile::String,
        figfile::String,
        ccdf_ref::Ornt{CCDF{NFr}}=nothing,
		qoilabel::String="",
        phpmlabel::String="",
        recompute=true,
		replot=true
    ) where NFr<:Real
    # NFr will usually be scalar from scrd.qois, but could be something more ad-hoc decided to plot after the fact 
    # TailStats instances to build
    # 1. one at fixed time (the target time)
    # 2. peak over the horizon
    # make these able to easily combine across different Branching instances


    # ------------- compute the tail statistics ----------
    if recompute
        Nmemb = size(ense)
        @assert length(qoi) == Nmemb
        ccdfs = Vector{CCDF}([])
        levels = isnothing(ccdf_ref) ? nothing : ccdf_ref.levels
        for whorl = 1:length(scrd.asts)
            membs = get_membs_by_whorl(whorl, scrd)
            push!(ccdfs, CCDF_empirical(qoi[membs]; levels))
        end
        jldopen(statsfile,"w") do ff
            ff["ccdfs"] = ccdfs
        end
        if !isnothing(qoi_gradients)
            ccdfs_linapprox = Vector{CCDF}([])
            for whorl = 1:length(scrd.asts)
                membs = get_membs_by_whorl(whorl, scrd)
                perts = reduce(hcat, scrd.perts[membs])'
                qois_linapprox = qoi[memb0] .+ perts * qoi_gradients[:,memb0]
                qoi_cov = something
                order = sortperm(qois_linapprox)
                push!(ccdfs, CCDF(qois_linapprox[order], Dist.ccdf(Dist.Normal(qoi[memb0], qoi_pert_std))))
                # TODO
            end
        end
    end

    if replot
        thmax = Resemble.theme_ax()
        thmleg = Resemble.theme_legend()
        ccdfs = jldopen(statsfile,"r") do ff
            return ff["ccdfs"]
        end
        # ------------- Plot ----------------------------------
        Nast = length(scrd.asts)
        fig = Figure(size=(450,100*Nast))
        lout = fig[1,1] = GridLayout()
        axinfo = map(1:Nast) do i
            ax = Axis(
                      lout[i,1]; thmax...,
                      xlabel=qoilabel, xlabelvisible=(i==Nast), xticklabelsvisible=(i==Nast),
                      ylabel=@sprintf("𝐴=\n%.1f", scrd.asts[i]*phpm.dtsnap), ylabelrotation=0, 
                      title=@sprintf("CCDFs, %s", phpmlabel), titlevisible=(i==1),
                     )
            lines!(ax, ccdfs[i].levels, ccdfs[i].excprobs; color=:firebrick)
            membs = get_membs_by_whorl(i,scrd)
            scatterlines!(ax, qoi[membs], 0.5.*ones(length(membs)); color=:blue, markersize=5, linewidth=0.75)
            for confint_width = [0,0.5]
                confint = quantile.(Ref(qoi[membs]), 1/2 .+ [-1,1].*(confint_width/2))
                for qq = confint
                    lines!(ax, qq.*ones(2), [0.45,0.55]; color=:blue, linewidth=0.75)
                end
                lines!(ax, confint, 0.55 .* ones(2); color=:blue, linewidth=0.75)
                lines!(ax, confint, 0.45 .* ones(2); color=:blue, linewidth=0.75)
            end
            if !isnothing(ccdf_ref)
                lines!(ax, ccdf_ref.levels, ccdf_ref.excprobs; color=:black, linestyle=(:dash,:dense))
            end
            return (ax,ccdfs[i].levels[1],ccdfs[i].levels[end])
        end
        axs,levlo,levhi = zip(axinfo...)
        xlims!.(axs,minimum(levlo),maximum(levhi))
        ylims!.(axs,-0.02,1.02)
        hlines!.(axs, Ref([0,1]); color=:grey79)
        rowgap!.(Ref(lout), 1:Nast-1, 0)
        
        save(figfile,fig)

    end
end
