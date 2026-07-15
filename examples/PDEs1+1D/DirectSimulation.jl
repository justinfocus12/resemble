include("../../src/ModAlgEns.jl")
include("./TruncatedBurgersHopf.jl")

mutable struct TBHDSScorecard{NFr<:Real} <: AbstractScorecard
    Nmem::Integer
    # TODO something about convergence of DS statistics
end

function extend_ensemble!(ens::AbstractEnsemble, scores::TBHDSScorecard, dspar::DSParams, tbhpar::TBHParams{Nfr}) where NFr<:Real
    Nmem = enssize(ens)
    sim = read_simstate(ens.

