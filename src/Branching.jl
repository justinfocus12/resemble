function get_pert(::AbstractMemberFDIC) end
function get_sime_pert(::AbstractMemberFDIC) end
function build_fdic_from_trunk end

abstract type AbstractNextWhorlRule end
struct UniformWhorls <: AbstractNextWhorlRule end

Base.@kwdef struct BranchingParams{NFr<:Real} <: AbstractAlgoParams
    # ----------- meant to be constant ----------
    sime_root::Int64 # when the "trunk" begins, which must be <= sime_target - astmax. GCMs will likely launch from a common restart placed at sime_root. 
    sime_target::Int64 # e.g., timing of the peak of the DS
    astmax::Int64 # Longest possible advance split time  (measured in snaps), which might determine when to seed restarts 
    bst::Int64 # how long after the target sime to run  (measured in snaps) 
    qoinames::NTuple{Nqoi,Symbol} where Nqoi
    # TODO expose more of the AST-choosing logic by including ASTRule as a field 
    # ----------- meant to be mutable ------------
    asts::Vector{Int64}
    whorlcaps::Vector{Int64}
end
function check(alpm::BranchingParams{NFr}) where NFr<:Real
     @assert alpm.sime_root <= alpm.sime_target - alpm.astmax
     @assert maximum(alpm.asts) == alpm.astmax
     return alpm
end
function fullsize(alpm::BranchingParams{NFr}) where NFr<:Real
    return 1 + sum(alpm.whorlcaps)
end

function slug(alpm::BranchingParams)
    s = @sprintf("Branching_starg%d_astmax%d_bst%d", alpm.sime_target, alpm.astmax, alpm.bst)
    return s
end

Base.@kwdef struct BranchingScorecard{NFr<:Real} <: AbstractScorecard{NFr}
    perts::Vector{Vector{NFr}} = []
    simes_pert::Vector{Int64} = []
    # convenience arrays to track tree structure 
    branchrank_by_memb::Vector{Int64} = [] # each member's seniority within its own whorl
    whorl_by_memb::Vector{Int64} = [] # which whorl each member branches from. 
    qois::NamedTuple{qoinames,NTuple{Nqoi,Vector{Array{NFr}}}} where {qoinames,Nqoi} # (quantity of interest, ensemble member, sime)
end
function BranchingScorecard(alpm::BranchingParams{NFr}) where NFr<:Real
    qois = (; (qn=>Vector{Array{NFr}}([]) for qn=alpm.qoinames)...)
    return BranchingScorecard{NFr}(; qois)
end

get_membs_by_whorl(whorl::Int64, scrd::BranchingScorecard) = findall(==(whorl), scrd.whorl_by_memb)
get_duration_trunk(alpm::BranchingParams{NFr}) where {NFr<:Real} = alpm.sime_target - alpm.sime_root + alpm.bst
get_duration(fdic::AbstractMemberFDIC, alpm::BranchingParams{NFr}, ) where {NFr<:Real} = alpm.sime_target - get_sime_init(fdic) + alpm.bst

function initialize_ensemble(fdic_root::AbstractMemberFDIC, alpm::BranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    # fdic_root must have an initial time at least Nsnap_asts[end] before the event. 
    @assert get_sime_init(fdic_root) == alpm.sime_target - alpm.astmax
    ense = Ensemble()
    scrd = BranchingScorecard(alpm)
    evolve_algo_state!(ense, scrd, fdic_root, alpm, phpm; parentmemb=nothing) 
    return ense, scrd
end

function extend_ensemble!(ense::Ensemble, scrd::BranchingScorecard{NFr}, alpm::BranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    # Allow the application code to either replicate part of trunk, or start afresh
    @assert size(ense)>0
    fdic = build_fdic_from_trunk(ense, scrd, alpm, phpm)
    evolve_algo_state!(ense, scrd, fdic, alpm, phpm; parentmemb=1)
end

function evolve_algo_state!(ense::Ensemble, scrd::BranchingScorecard{NFr}, fdic::AbstractMemberFDIC, alpm::BranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}; parentmemb::Ornt{Int64}) where NFr<:Real
    # ---------- the main computation happens here ---------
    qois = integrate_and_observe(phpm, fdic, alpm) 
    # ------------------------------------------------------
    for qoiname = alpm.qoinames
        push!(scrd.qois[qoiname], qois[qoiname])
    end
    push!(scrd.perts, get_pert(fdic))
    push!(scrd.simes_pert, get_sime_pert(fdic))
    ast_new = alpm.sime_target-get_sime_pert(fdic)
    whorl = findfirst(==(ast_new), alpm.asts)
    @infiltrate isnothing(whorl)
    push!(scrd.whorl_by_memb, whorl) 
    whorl_size = sum(==(whorl), scrd.whorl_by_memb)
    push!(scrd.branchrank_by_memb, whorl_size)
    add_member!(ense, EnsembleMember(fdic, get_sime_init(fdic), get_duration(fdic,alpm)); parentmemb)
end

# -------- Common ways the next AST might be chosen --------
# TODO make multiple dispatches of a single function, set_next_whorl, and dispatch on a "rule" type where UniformCapaticity will be one subtype 
function set_next_whorl(rule::UniformWhorls, scrd::BranchingScorecard{NFr}, alpm::BranchingParams{NFr}) where NFr<:Real
    Nast = length(alpm.asts)
    whorl_populations = length.(get_membs_by_whorl.(1:Nast, Ref(scrd)))
    i_astnew = argmax(alpm.whorlcaps .- whorl_populations)
    return i_astnew
end
# -----------------------------------------------------------
# ----------- Post-analysis ------------

function load_qoi(ense::Ensemble, scrd::BranchingScorecard{NFr}, qoiname::Symbol) where NFr<:Real
    return map(m->scrd.qois[qoiname][m], 1:size(ense))
end

function plot_spaghetti_qoi(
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
    plot_spaghetti_qoi!(ax, ense, scrd, alpm, qoiname, tofs, dtodfs)
    leg = Legend(lout[1,2], ax, qoilabel; thmleg...)
    save(joinpath(plotdir,"spaghetti_$(qoiname).png"), fig)
end



function plot_qoi_spaghetti!(
        ax::Axis,
        ense::Ensemble, scrd::BranchingScorecard{NFr}, alpm::BranchingParams{NFr}, qoiname::Symbol;
        tofs::Function=identity, # time as a function of sime 
        dtofds::Function=identity, # time as a function of sime 
    ) where NFr<:Real
    Nmemb = Resemble.size(ense)
    tsnapss = collect(map(memb->tofs.(load_sime(memb, ense)), 1:Nmemb))

    for whorl = 1:length(alpm.asts)
        ast = alpm.asts[whorl]
        membs = get_membs_by_whorl(whorl,scrd)
        it1 = alpm.astmax - ast + 1
        # ---- klug for plotting order ---
        membs = setdiff(membs,1)
        if whorl == length(alpm.asts); push!(membs, 1); end
        # --------------
        println("starting to spaghetti-plot whorl = $(whorl), with ast = $(ast)")
        for i_memb = 1:length(membs)
            memb = membs[i_memb]
            @show memb
            linargs = memb==1 ? (; color=:black, linestyle=(:dash,:dense)) : (; color=whorl, colormap=:lightrainbow, colorrange=(1,length(alpm.asts)))
            labelargs = memb==1 ? (; label="ctrl") : i_memb==1 ? (; label=@sprintf("𝐴 = %.2f", dtofds(alpm.asts[whorl]))) : (;)
            it1plot = memb==1 ? 1 : it1
            try
                lines!(ax,tsnapss[memb][it1plot:end], scrd.qois[qoiname][memb][it1plot:end]; linargs..., labelargs...)
            catch err
                @infiltrate
            end

        end
        vlines!(ax, tofs(alpm.sime_target - ast); color=whorl, colormap=:lightrainbow, colorrange=(1,length(alpm.asts)))
        vlines!(ax, tofs(alpm.sime_target); color=:black, linestyle=(:dash,:dense))
    end
end

function compute_plot_stats(
        qoi::Vector{NFr},
		ense::Ensemble,
		scrd::BranchingScorecard{NFr},
		phpm::AbstractPhysicsParams{NFr},
		alpm::BranchingParams{NFr},
        ; 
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
        for whorl = 1:length(alpm.asts)
            membs = get_membs_by_whorl(whorl, scrd)
            push!(ccdfs, CCDF_empirical(qoi[membs]; levels))
        end
        jldopen(statsfile,"w") do ff
            ff["ccdfs"] = ccdfs
        end
    end

    if replot
        thmax = Resemble.theme_ax()
        thmleg = Resemble.theme_legend()
        ccdfs = jldopen(statsfile,"r") do ff
            return ff["ccdfs"]
        end
        # ------------- Plot ----------------------------------
        fig = Figure(size=(400,400))
        lout = fig[1,1] = GridLayout()
        Nast = length(alpm.asts)
        axinfo = map(1:Nast) do i
            ax = Axis(
                      lout[i,1]; thmax...,
                      xlabel=qoilabel, xlabelvisible=(i==Nast), xticklabelsvisible=(i==Nast),
                      ylabel=@sprintf("𝐴=\n%.1f", alpm.asts[i]*phpm.dtsnap), ylabelrotation=0, 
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





