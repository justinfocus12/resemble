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
function dimxw(oup::OrnsteinUhlenbeckProcess)
    return size(oup.S)
end
function QuadraticPotentialOverdampedLangevin(stiffnesses::Vector{NFr}, noises::Vector{NFr}) where NFr<:Real
    A = -LA.diagm(stiffnesses)
    S = LA.diagm(noises)
    return OrnsteinUhlenbeckProcess(A, S)
end

function QuadraticPotentialOverdampedLangevin(stiffness::NFr, noise::NFr) where NFr<:Real
    return QuadraticPotential(reshape(stiffness, (1,1)), reshape(noise, (1,1)))
end

function QuadraticPotentialLangevin(mass::NFr, stiffness::NFr, damping::NFr, thermalnoise::NFr) where NFr<:Real
    # dx = v*dt 
    # mass*dv = -(stiffness*x + friction*v)*dt + noise*dw
    A = zeros(NFr, (2,2))
    A[1,2] = 1.0
    A[2,1] = -stiffness/mass
    A[2,2] = -damping/mass
    S = zeros(NFr, (2,1))
    S[2,1] = thermalnoise/mass
    return OrnsteinUhlenbeckProcess(A, S)
end


Base.@kwdef struct OrnsteinUhlenbeckSimulation{NFr<:Real}
    t::Rational{Int64}
    x::Vector{NFr}
    dw::Vector{NFr}
    rng::Random.AbstractRNG
end

function timestep!(ousim::OrnsteinUhlenbeckSimulation{NFr}, oupro::OrnteinUhlenbeckProcess{NFr}, dt::Rational{Int64}) where NFr<:Real
    Random.randn!(ousim.rng, ousim.dw)
    ousim.x .+= ((oup.A*ousim.x).*ousim.dt) .+ ((oup.S*ousim.dw).*sqrt(dt))
    ousim.t += dt
end

function run_trajectory(oupro::OrnsteinUhlenbeckProcess{NFr}, x_init::Vector{NFr}, rngseed::Int64, t0::Rational{Int64}, dt::Rational{Int64}, Nt::Int64)
    dim_x,dim_w = dimxw(oup)
    xs = zeros(NFr, (dim_x, duration+1))
    ts = t_init .+ dt.*(0:Nt)
    xs[:,0] .= x_init
    ousim = OrnsteinUhlenbeckSimulation(; t=t_init, x=x_init, dw=zeros(NFr,dim_w), rng=Random.MersenneTwister(rngseed))
    for it = 1:Nt
        timestep!(ousim, oupro, dt)
        xs[:,it] .= ousim.x
    end
    return (ts,xs)
end








