include("./ModAlgEns.jl")

Base.@kwdef struct MiniBranchParams{NFr<:Real} <: AbstractAlgoParams
    sime_init::Int64  # sime for "snapshot time": (physical time) / (snapshot interval)
    Nsnap_trunk::Int64
    Nsnap_branch::Int64
    Nbranch::Ref{Int64} # we might want to extend the number of branches 
    # TODO extend to an S2S-like dataset 
end
function strrep(par::MiniBranchParams)
    s = @sprintf("MiniBranch_sinit%d_Nstr%d_Nsbr%d_Nbr%d", getfield.(par, (:sime_init, :Nsnap_trunk, :Nsnap_branch, :Nbranch))...)
    return s
end

mutable struct MiniBranchScorecard{NFr<:Real,PT<:AbstractPerturbation} <: AbstractScorecard
    rng::Random.AbstractRNG
    obs_vals::Vector{Vector{NFr}}  # values of observable function along trajectories (only one allowed) 
    init_perts::Vector{AbstractPerturbation} # scalar perturbations only 
    function MiniBranchScorecard{NFr,PT}(alpa::AbstractAlgoParams, seed::Int64) where {NFr<:Real,PT<:AbstractPerturbation}
        rng = Random.MersenneTwister(seed)
        obs_vals = Vector{Vector{NFr}}([])
        init_perts = Vector{PT}([])
        return new(rng, obs_vals, init_perts)
    end
end

function extend_ensemble!(ense::Ensemble, scrd::MiniBranchScoreCard, alpm::MiniBranchParams, phpm::AbstractPhysicsParams)
    Nmem = enssize(ense)
    if Nmem == 0
        # Create the ancestor from other initial condition file, or spinup
        sime_init = alpm.sime_init
        Nsnap = alpm.Nsnap_trunk
        fdic = build_fdic_from_scratch(sime_init, Nsnap) # the only information needed from alpm is the initial time 
        init_pert = build_null_perturbation(alpm, phpm)
    else
        i_branch = Nmem
        sime_init = alpm.sime_init + alpm.Nsnap_trunk
        Nsnap = alpm.Nsnap_branch
        fdic = build_fdic_from_ancestor(ense.memlist[1].fdic, split_sime, Nsnap_branch)
        init_pert = build_perturbation(scrd, alpm, phpm)
    end
    perturb_fdic!(fdic, init_pert) 
    # ---------- the main computation happens here ---------
    obs_val = integrate(phpm, fdic)
    # ------------------------------------------------------
    push!(scrd.obs_vals, obs_val)
    add_member!(ense, EnsembleMember(fdic, sime_init, Nsnap); parent=(Nmem==0 ? nothing : Nmem))
end





