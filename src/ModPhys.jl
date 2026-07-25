#export AbstractPhysicParams,
#       AbstractPerturbation

abstract type AbstractPhysicsParams{NFr<:Real} end # the underlying simulation 
abstract type AbstractPerturbation{NFr<:Real} end  # exogenous forcing on the intrinsic physics 
