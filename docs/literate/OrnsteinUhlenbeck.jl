Base.@kwdef struct OrnsteinUhlenbeckProcess{NFr<:Real}
    # dX(t) = A*X(t)dt + s*dW(t)
    A::Matrix{NFr}
    s::Matrix{NFr}
end

function OrnsteinUhlenbeckProcess1D(a::NFr, s::NFr) where NFr<:Real
    return OrnsteinUhlenbeckProcess([a], [s])
end


