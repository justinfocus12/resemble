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
    whorl_by_memb::Vector{Int64} = [] # which whorl each member branches from. 
    branchrank_by_memb::Vector{Int64} = [] # each member's seniority within its own whorl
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
    @assert enssize(ense)>0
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
    return map(m->ense.scrd.qois[qoiname][m], 1:Ensemble.enssize(ense))
end

function plot_spaghetti(
        ense::Ensemble, scrd::BranchingScorecard{NFr}, alpm::BranchingParams{NFr}, qoiname::Symbol;
        plotdir::String,
        label::String="",
        tofs::Function=identity, # time as a function of sime 
    ) where NFr<:Real
    sroot = alpm.sime_root 
    starg = alpm.sime_target
    Nsnap_trunk = get_Nsnap_trunk(alpm)
    Nmemb = Resemble.enssize(ense)
    ts_pert = tofs.(scrd.simes_pert)
    Nast = length(alpm.asts)

    thmax = theme_ax()
    fig = Figure(size=(600,240))
    lout = fig[1,1] = GridLayout()
    ax = Axis(lout[1,1]; thmax..., xlabel=@sprintf("𝑡−%.2f", t0), title=label)
    for memb = vcat(2:Nmemb, 1) 
        ss = get_sime_root(memb).+(0:get_Nsnap(memb)-1)
        ts = tofs.(ss)
        linargs = (
                   memb==1 ? (;color=:black,linestyle=(:dash,:dense)) : 
                   (;color=ts_pert[memb], colorrange=extrema(ts_pert), colormap=:managua, linestyle=(:solid)) 
                  )
        lines!(ax, ts, scrd.qois[qoiname][memb]; linargs...,)
        scatter!(ax, ts_pert[memb], scrd.Ss[memb]; color=:red, marker=:star6)
    end

    vlines!(ax, ts_pert; linestyle=(:dash,:dense), linewidth=0.5, color=ts_pert, colormap=:managua, colorrange=extrema(ts_pert))
    save(joinpath(plotdir,"spaghetti.png"), fig)
end


