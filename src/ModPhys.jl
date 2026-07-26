#export AbstractPhysicParams,
#       AbstractPerturbation

abstract type AbstractPhysicsParams{NFr<:Real} end # constant parameters for the simulation 
abstract type AbstractPhysicsState{NFr<:Real} end # state vector for the underlying smulation 
abstract type AbstractPerturbation{NFr<:Real} end  # exogenous forcing on the intrinsic physics 
