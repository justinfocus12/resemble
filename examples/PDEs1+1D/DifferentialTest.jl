include("../../src/ModAlgEns.jl")
include("./TruncatedBurgersHopf.jl")



mutable struct TBHDFScorecard{NFr<:Real} <: AbstractScorecard 
    edens_max::NFr # energy density 
    edens_max_timing::Integer # the trajectory timestep where the max occurs. It can be zero, which signifies the branch point from its ancestor. 
end
