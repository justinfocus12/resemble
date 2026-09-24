# ---------- 
# Multiple whorls branching off of a single "trunk", in advance of a pre-chosen "target time" 
# ----------
function get_pert(::AbstractMemberFDIC) end
function get_sime_pert(::AbstractMemberFDIC) end
function build_fdic_from_trunk end

Base.@kwdef struct BranchingParams{NFr<:Real} <: AbstractAlgoParams
    sime_target::Int64 # e.g., timing of the peak of the DS
    astmax::Int64 # Longest possible advance split time  (measured in snaps), which might determine when to seed restarts 
    bst::Int64 # how long after the target sime to run  (measured in snaps) 
    sime_root::Int64 # when the "trunk" begins, which must be <= sime_target - astmax. GCMs will likely launch from a common restart placed at sime_root. 
    qoinames::NTuple{Nqoi,Symbol} where Nqoi
    #Nparent::Ref{Int64} rather than having multiple parents in one "algorithm", we will implement EnsembleBranching by composition with a higher-order algorithm 
end

function slug(alpm::BranchingParams)
    s = @sprintf("Branching_starg%d_astmax%d_bst%d", alpm.sime_target, alpm.astmax, alpm.bst)
    return s
end

Base.@kwdef struct BranchingScorecard{NFr} <: AbstractScorecard{NFr}
    perts::Vector{Vector{NFr}} = []
    simes_pert::Vector{Int64} = []
    # convenience arrays to track tree structure 
    asts::Vector{Int64} # the list of possible ASTs to try (measured in snap intervals). Allow to be extended adaptively. 
    whorl_of_memb::Vector{Int64} # which whorl each member branches from. 
    branchrank_of_memb::Vector{Int64} # each member's seniority within its own whorl
    qois::NamedTuple{qoinames,NTuple{Nqoi,Vector{Vector{NFr}}}} where {qoinames,Nqoi} # (quantity of interest, ensemble member, sime)
    function BranchingScorecard(NFr::Type{<:Real}, alpm::BranchingParams)
        qois = (; (qn=>Vector{Vector{NFr}}([]) for qn=alpm.qoinames)...)
        asts = [astmax]
        whorl_of_memb = [1]
        branchrank_of_memb = [1]
        return new{NFr}(; qois)
    end
end

get_membs_by_whorl(whorl::Int64, scrd::BranchingScorecard) = findall(==(whorl), scrd.whorl_of_memb)
get_duration_trunk(alpm::BranchingParams{NFr}) where {NFr<:Real} = alpm.sime_target - alpm.sime_root + alpm.bst
get_duration(fdic::AbstractMemberFDIC, alpm::BranchingParams{NFr}, ) where {NFr<:Real} = alpm.sime_target - get_sime_init(fdic) + alpm.bst

function initialize_ensemble(fdic_root::AbstractMemberFDIC, alpm::BranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    # fdic_root must have an initial time at least Nsnap_asts[end] before the event. 
    @assert get_sime_init(fdic_root) <= alpm.sime_target - alpm.astmax
    ense = Ensemble()
    scrd = BranchingScorecard{NFr}(alpm)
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
    if !(ast_new in alpm.asts)
        push!(alpm.asts, ast_new)
    end
    whorl = findfirst(==(ast_new), alpm.asts)
    whorl_size = sum(==(whorl), scrd.whorl_of_memb)
    push!(scrd.branchrank_of_memb, 1+whorl_size)
    push!(scrd.whorl_of_memb, whorl) 
    add_member!(ense, EnsembleMember(fdic, get_sime_init(fdic), get_Nsnap(fdic,alpm)); parentmemb=parentmemb)
end

# -------- Common ways the next AST might be chosen --------
function set_next_ast_uniform_capacity(asts::Vector{Int64}, scrd::BranchingScorecard{NFr}) where NFr<:Real
    Nast = length(asts)
    whorl_sizes = get_membs_by_whorl.(1:Nast, scrd)
    order = sortperm(asts)
    i_ast = order[findfirst(==(minimum(whorl_sizes)), whorl_sizes[order])]
    return i_ast
end
# -----------------------------------------------------------
# ----------- Plotting ------------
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


