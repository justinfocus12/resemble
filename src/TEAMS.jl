function get_pert end
function build_fdic_from_trunk end
function get_sime_init end
#

Base.@kwdef struct TEAMSParams{NFr<:Real} <: AbstractAlgoParams
    branches::Vector{BranchingParams{NFr}} # meta???
    sime_root::Int64
    sime_target::Int64 # e.g., timing of the peak of the progenitor (DS) 
    asts::Vector{Int64} # the list of possible ASTs to try (measured in snap intervals)
    bst::Int64 
    Nbranch_per_ast::Ref{Int64} 
    sime_peak_max_drift::Int64
    #Nparent::Ref{Int64} rather than having multiple parents in one "algorithm", we will implement EnsembleBranching by composition with a higher-order algorithm 
end

function fullsize(alpm::BranchingParams)
    return 1 + alpm.Nbranch_per_ast[] * length(alpm.asts) 
end

function slug(alpm::BranchingParams)
    s = @sprintf("Branching_ast%d-%d", alpm.asts[[1,end]]...)
    return s
end

Base.@kwdef struct BranchingScorecard{NFr} <: AbstractScorecard{NFr}
    perts::Vector{Vector{NFr}} = []
    simes_pert::Vector{Rational{Int64}} = []

    Rs::Vector{Vector{NFr}} = [] # time-dependent intensity function for each ensemble member 
    Rs_jac::Vector{Matrix{NFr}} = [] # Jacobians (computed with autodiff)
    Ss::Vector{NFr} = [] # peak intensities 
    Ss_jac::Vector{Vector{NFr}} = []
    simes_peak::Vector{Rational{Int64}} = []

    # Leave the specific storage mechanism for the trunk up to the application. 
    Rs_trunk::Vector{NFr} = []
    S_trunk::Ref{NFr} = Ref(NFr(NaN))
    sime_peak_trunk::Ref{Rational{Int64}} = Ref(0//1)
    #function BranchingScorecard(NFr::Type{<:Real})
    #    perts = Vector{Vector{NFr}}([])
    #    simes_pert = Vector{Int64}([])
    #    Rs = Vector{Vector{NFr}}([])
    #    Rs_jac = Vector{Matrix{NFr}}([])
    #    Ss = Vector{NFr}([])
    #    Ss_jac = Vector{Vector{NFr}}([])
    #    simes_peak = Vector{Rational{Int64}}([])
    #    Rs_trunk = Vector{NFr}([])
    #    S_trunk = 
    #    return new{NFr}(perts, simes_pert, Rs, Rs_jac, Ss, Ss_jac, simes_peak, Rs_trunk, S_trunk, sime_peak_trunk)
    #end
end

function get_Nsnap_trunk(alpm::BranchingParams{NFr}) where NFr<:Real
    return alpm.sime_target-alpm.sime_root+alpm.bst+1
end

function get_Nsnap_branch(fdic_branch::AbstractMemberFDIC, alpm::BranchingParams{NFr}, ) where NFr<:Real
    return alpm.sime_target - get_sime_init(fdic_branch) + alpm.bst + 1
end

function initialize_ensemble(fdic_root::AbstractMemberFDIC, alpm::BranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    # fdic_root must have an initial time at least Nsnap_asts[end] before the event. 
    ense = Ensemble()
    scrd = BranchingScorecard{NFr}()
    Nsnap_trunk = get_Nsnap_trunk(alpm)
    evolve_algo_state!(ense, scrd, fdic_root, Nsnap_trunk, nothing, alpm, phpm) 
    return ense, scrd
end


function extend_ensemble!(ense::Ensemble, scrd::BranchingScorecard{NFr}, alpm::BranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}, trajdir::String) where NFr<:Real
    # Allow the application code to either replicate part of trunk, or start afresh
    Nmemb = enssize(ense)
    @assert Nmemb>0
    trunk = 1 # which membr it is in the ensemble 
    trunkEM = ense.memlist[trunk]
    # determine which AST is next on the docket 
    Nbranch_sofar_total = length(Graphs.outneighbors(ense.famtree, trunk))
    i_ast = mod(Nbranch_sofar_total, length(alpm.asts)) + 1
    i_branch_at_this_ast = div(Nbranch_sofar_total, length(alpm.asts)) + 1
    sime_pert = alpm.sime_target - alpm.asts[i_ast] #parentEM.sime_init + parentEM.Nsnap - 1
    #pert = phpm.pert_scale * NFr(van_der_corput(branch+1) - 1//2)
    fdic = build_fdic_from_trunk(trunkEM.fdic, sime_pert, i_branch_at_this_ast, Nmemb, scrd, alpm, phpm, trajdir)
    Nsnap_branch = get_Nsnap_branch(fdic, alpm)
    evolve_algo_state!(ense, scrd, fdic, Nsnap_branch, trunk, alpm, phpm)
end

function evolve_algo_state!(ense::Ensemble, scrd::BranchingScorecard{NFr}, fdic::AbstractMemberFDIC, Nsnap::Int64, parent::Ornt{Int64}, alpm::BranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    # ---------- the main computation happens here ---------
    Rsnaps_jac,Rsnaps,S_jac,S,sime_peak = integrate_and_observe(phpm, fdic, alpm) 
    # ------------------------------------------------------
    push!(scrd.perts, get_pert(fdic))
    push!(scrd.Rs, Rsnaps)
    push!(scrd.Rs_jac, Rsnaps_jac)
    push!(scrd.Ss, S)
    push!(scrd.Ss_jac, S_jac)
    push!(scrd.simes_peak, sime_peak)
    if enssize(ense) == 0
        append!(scrd.Rs_trunk, Rsnaps)
        scrd.S_trunk[] = S
        scrd.sime_peak_trunk[] = sime_peak
    end

    add_member!(ense, EnsembleMember(fdic, get_sime_init(fdic), Nsnap); parent=parent)
end

# ----------- Plotting ------------
function plot_spaghetti(
        ense::Ensemble, scrd::BranchingScorecard{NFr}, alpm::BranchingParams{NFr};
        plotdir::String,
        label::String="",
    ) where NFr<:Real

    t0,dtsnap,Nsnap = getfield.(Ref(ense.memlist[1].fdic), (:t_init,:dtsnap,:Nsnap))
    Nmemb = Resemble.enssize(ense)
    ts = t0 .+ (0:Nsnap-1).*dtsnap
    ts_peak = t0 .+ (scrd.simes_peak.-alpm.sime_root).*dtsnap
    ts_pert = [ense.memlist[memb].fdic.t_pert for memb=1:Nmemb]
    Nast = length(alpm.asts)

    thmax = theme_ax()
    fig = Figure(size=(600,240))
    lout = fig[1,1] = GridLayout()
    ax = Axis(lout[1,1]; thmax..., xlabel=@sprintf("𝑡−%.2f", t0), title=label)
    for memb = vcat(2:Nmemb, 1) 
        linargs = (
                   memb==1 ? (;color=:black,linestyle=(:dash,:dense)) : 
                   (;color=ts_pert[memb], colorrange=extrema(ts_pert), colormap=:managua, linestyle=(:solid)) 
                  )
        lines!(ax, ts, scrd.Rs[memb]; linargs...,)
        scatter!(ax, ts_pert[memb], scrd.Ss[memb]; color=:red, marker=:star6)
    end

    vlines!(ax, ts_pert; linestyle=(:dash,:dense), linewidth=0.5, color=ts_pert, colormap=:managua, colorrange=extrema(ts_pert))



    save(joinpath(plotdir,"spaghetti.png"), fig)
end
# ----------- Quantitative post-analysis ---------------



