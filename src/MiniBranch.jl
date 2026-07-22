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

mutable struct MiniBranchScorecard{NFr<:Real} <: AbstractScorecard
    rng::Random.AbstractRNG
    obs_vals::Vector{Vector{NFr}}  # values of observable function along trajectories (only one allowed) 
    init_perts::Vector{NFr} # scalar perturbations only 
    function MiniBranchScorecard{NFr}(alpa::AbstractAlgoParams, seed::Int64) where NFr<:Real
        rng = Random.MersenneTwister(seed)
        target_observables = Vector{Vector{NFr}}([])
        initial_perturbations = Vector{NFr}([])
        return new(rng, target_observables, initial_perturbations)
    end
end

function extend_ensemble!(ense::Ensemble, scrd::MiniBranchScoreCard, alpm::MiniBranchParams, phpm::AbstractPhysicsParams)
    Nmem = enssize(ens)



