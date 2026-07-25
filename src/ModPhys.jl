#export AbstractPhysicParams,
#       AbstractPerturbation

abstract type AbstractPhysicsParams{NFr<:Real} end # the underlying simulation 
abstract type AbstractPerturbation end  # exogenous forcing on the intrinsic physics 
