include("./ModAlgEns.jl")

Base.@kwdef struct MiniBranchParams{NFr<:Real} <: AbstractAlgoParams
    sime_root::Int64  # sime for "snapshot time": (physical time) / (snapshot interval)
    Nsnap_trunk::Int64
    Nsnap_branch::Int64
    Nbranch::Ref{Int64} # we might want to extend the number of branches 
    # TODO extend to an S2S-like dataset 
end
function slug(par::MiniBranchParams)
    s = @sprintf("MiniBranch_sinit%d_Nstr%d_Nsbr%d_Nbr%d", getfield.(par, (:sime_root, :Nsnap_trunk, :Nsnap_branch, :Nbranch))...)
    return s
end

mutable struct MiniBranchScorecard{NFr<:Real} <: AbstractScorecard
    rng::Random.AbstractRNG
    obs_vals::Vector{Vector{NFr}}  # values of observable function along trajectories (only one allowed) 
    init_perts::Vector{AbstractPerturbation{NFr}} # scalar perturbations only 
    function MiniBranchScorecard{NFr}(alpa::AbstractAlgoParams, seed::Int64) where NFr<:Real
        rng = Random.MersenneTwister(seed)
        obs_vals = Vector{Vector{NFr}}([])
        init_perts = Vector{NFr}([])
        return new(rng, obs_vals, init_perts)
    end
end

function initialize_ensemble(fdic_root::AbstractMemberFDIC, alpm::MiniBranchParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    obs_val = integrate(phpm, fdic_root) #
    push!(scrd.obs_vals, obs_val)
    add_member!(ense, EnsembleMember(fdic, sime_init, Nsnap); parent=(Nmem==0 ? nothing : Nmem))
end



function extend_ensemble!(ense::Ensemble, scrd::MiniBranchScoreCard{NFr}, alpm::MiniBranchParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    Nmem = enssize(ense)
    if Nmem == 0
        # Create the ancestor from other initial condition file, or spinup
        sime_init = alpm.sime_root
        fdic = build_fdic_from_scratch(sime_init, alpm, phpm) # the only information needed from alpm is the initial time 
    else
        i_branch = Nmem
        sime_init = alpm.sime_root + alpm.Nsnap_trunk
        pert = van_der_corput(NFr, i_branch)
        fdic = build_fdic_from_ancestor(ense.memlist[1].fdic, sime_init, pert, alpm, phpm) # more generally, make this a function of scrd, e.g., for adaptive optimization  
    end
    perturb_fdic!(fdic, init_pert) 
    # ---------- the main computation happens here ---------
    obs_val = integrate(phpm, fdic) #
    # ------------------------------------------------------
    push!(scrd.obs_vals, obs_val)
    add_member!(ense, EnsembleMember(fdic, sime_init, Nsnap); parent=(Nmem==0 ? nothing : Nmem))
end





