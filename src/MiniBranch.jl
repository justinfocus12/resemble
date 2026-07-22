include("./ModAlgEns.jl")

mutable struct MiniBranchScorecard{NFr<:Real} <: AbstractScorecard
    rng::Random.AbstractRNG
    target_observable::Vector{Vector{NFr}} 
    initial_perturbations::Vector{NFr} # one-dimensional only 
    function MiniBranchScorecard{NFr}(algpar::AbstractAlgoParams, seed::Int64) where NFr<:Real
        rng = Random.MersenneTwister(seed)
        target_observables = Vector{Vector{NFr}}([])
        initial_perturbations = Vector{NFr}([])
        return new(rng, target_observables, initial_perturbations)
    end
end
