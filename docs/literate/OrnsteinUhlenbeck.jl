import LinearAlgebra as LA
Base.@kwdef struct OrnsteinUhlenbeckProcess{NFr<:Real}
    # dX(t) = A*X(t)dt + s*dW(t)
    A::Matrix{NFr}
    S::Matrix{NFr}
    function OrnsteinUhlenbeck(A::Matrix{NFr}, S::Matrix{NFr})
        dim_x = size(A,1)
        @assert size(A,2) == dim_x
        @assert size(S,1) == dim_x
        dim_w = size(S,2)
        @assert dim_w <= dim_x
        return new(A, S)
    end
end

function QuadraticPotentialOverdampedLangevin(stiffnesses::Vector{NFr}, noises::Vector{NFr}) where NFr<:Real
    A = -LA.diagm(stiffnesses)
    S = LA.diagm(noises)
    return OrnsteinUhlenbeckProcess(A, S)
end

function QuadraticPotentialOverdampedLangevin(stiffness::NFr, noise::NFr) where NFr<:Real
    return QuadraticPotential(reshape(stiffness, (1,1)), reshape(noise, (1,1)))
end

function QuadraticPotentialLangevin(mass::NFr, stiffness::NFr, friction::NFr, noise::NFr) where NFr<:Real
    # dx = v*dt 
    # mass*dv = -(stiffness*x + friction*v)*dt + noise*dw
    A = zeros(NFr, (2,2))
    A[1,2] = 1.0
    A[2,1] = -stiffness/mass
    A[2,2] = -friction/mass
    S = zeros(NFr, (2,1))
    S[2,1] = noise/mass
    return OrnsteinUhlenbeckProcess(A, S)
end







