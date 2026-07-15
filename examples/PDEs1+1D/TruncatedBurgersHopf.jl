
using JLD2: jldopen, @load
using Infiltrator: @infiltrate
using Statistics: quantile, median, mean
using Printf: @sprintf
import Random

include("../../src/ModAlgEns.jl")

struct TBHFDIC{NFr<:Real} <: AbstractMemberFDIC
    init_cond_filepath::Union{Nothing,String},
    output_dirpath::String,
    pert::Vector{NFr},
    history_filename::String,
end
    

Base.@kwdef struct TBHParams{NFr<:Real} <: AbstractPhysicsParams
    kmax::Integer = 16
    dt::NFr = 0.01
    dtsperout::Integer = 5 # how many numerical timesteps per output 
end

struct TBHSim{NFr}
    # All information needed to timestep 
    # State vector
    u::Vector{NFr}
    # Tendency
    dtu::Vector{NFr}
    usq::Vector{NFr}
    # Scratch for Runge-Kutta 
    urks::Vector{Vector{NFr}}   
    usqrks::Vector{Vector{NFr}}  
    dturks::Vector{Vector{NFr}}
    usteprk::Vector{NFr} # the total accumulated 
    function TBHSim(par::TBHParams{NFr}) where NFr<:Real
        u,dtu,usq,usteprk = ntuple(_->zeros(NFr,2*par.kmax+1), 4)
        urks,usqrks,dturks = ntuple(_->collect(map(_->zeros(NFr,2*par.kmax+1), 1:4)), 3)
        return new{NFr}(u,dtu,usq,urks,usqrks,dturks,usteprk)
    end
end
function TBHSim(par::TBHParams{NFr}, seed::Integer) where NFr<:Real
    rng = Random.MersenneTwister(seed)
    sim = TBHSim(par)
    sim.u[2:end] .= Random.rand(rng, NFr, 2*par.kmax)
    # Synchronize the scratch variables 
    synchronize!(sim, par)
    return sim
end

function synchronize!(sim::TBHSim, par::TBHParams)
    sim.usq .= sim.u.^2
    tendency!(sim.dtu, sim.usq, sim.u, par.kmax)
end

function tendency!(dtu::Vector{NFr}, usq::Vector{NFr}, u::Vector{NFr}, kmax::Integer) where NFr<:Real
    # u = [u0, Re{u1}, ..., Re{ukmax}, Im{u1}, ..., Im{ukmax}]
    
    u0 = @view(u[1:1])
    ure = @view(u[2:(kmax+1)])
    uim = @view(u[(kmax+2):(2*kmax+1)])
    
    usq0 = @view(usq[1:1])
    usqre = @view(usq[2:(kmax+1)])
    usqim = @view(usq[(kmax+2):(2*kmax+1)])

    dtu0 = @view(dtu[1:1])
    dture = @view(dtu[2:(kmax+1)])
    dtuim = @view(dtu[(kmax+2):(2*kmax+1)])

    usq .= 0
    dtu .= 0
    # Fill in the usq array
    usq0[1] = u0[1]^2 + 2*(sum(ure.^2) + sum(uim.^2))
    for k = 1:kmax
        for m = 1:k-1
            usqre[k] += (ure[m] * ure[k-m] - uim[m]*uim[k-m])
            usqim[k] += (ure[m] * uim[k-m] + uim[m]*ure[k-m])
        end
        usqre[k] += 2 * u0[1] * ure[k] 
        usqim[k] += 2 * u0[1] * uim[k] 
        for m = (k+1):kmax
            usqre[k] += 2 * (ure[m] * ure[m-k] + uim[m] * uim[m-k])
            usqim[k] += 2 * (ure[m] * (-uim[m-k]) + uim[m] * ure[m-k])
        end
    end
    dture .= (1/2) .* (1:kmax) .* usqim
    dtuim .= -(1/2) .* (1:kmax) .* usqre
    return
end

function timestep!(sim::TBHSim{NFr}, par::TBHParams{NFr}) where NFr<:Real
    for i=1:4
        copyto!(sim.urks[i], sim.u)
    end
    sim.usqrks[1] .= sim.urks[1].^2
    tendency!(sim.dturks[1], sim.usqrks[1], sim.urks[1], par.kmax)
    sim.urks[2] .+= (par.dt/2).*sim.dturks[1]
    sim.usqrks[2] .= sim.urks[2].^2
    tendency!(sim.dturks[2], sim.usqrks[2], sim.urks[2], par.kmax)
    sim.urks[3] .+= (par.dt/2).*sim.dturks[2]
    sim.usqrks[3] .= sim.urks[3].^2
    tendency!(sim.dturks[3], sim.usqrks[3], sim.urks[3], par.kmax)
    sim.urks[4] .+= par.dt.*sim.dturks[3]
    sim.usqrks[4] .= sim.urks[4].^2
    tendency!(sim.dturks[4], sim.usqrks[4], sim.urks[4], par.kmax)
    # Collect the total increment
    sim.usteprk .= 0
    for (i,coef) in enumerate([1,2,2,1])
        sim.usteprk .+= coef.*sim.dturks[i]
    end
    sim.usteprk .*= (par.dt/6)
    sim.u .+= sim.usteprk
    synchronize!(sim, par)
end

# ------------- begin Observables -----------------
function meansquare(u::Vector{NFr}) where NFr<:Real
    return u[1]^2 .+ 2*sum(abs2.(u[2:end]))
end
function energy(sim::TBHSim)
    return meansquare(sim.u)/2
end
function energy_tendency(sim)
    return sim.u[1]*sim.dtu[1] .+ 2*sum(sim.u[2:end] .* sim.dtu[2:end])
end

#
# ------------- end Observables -----------------------------
#
function integrate!(sim::TBHSim{NFr}, t_init::NFr, par::TBHSim{NFr}, num_steps::Integer; outfile::Ornt{String}=nothing) where NFr<:Real
    uoft = zeros(NFr, (2*par.kmax, num_steps+1))
    uoft[:,1] .= sim.u
    for it_out = 2:num_steps
        for it_step = 1:par.dtsperout
            timestep!(sim, par)
        end
        uoft[:,it_out] .= sim.u
    end
    toft = t_init .+ (1:num_steps)
    if !isnothing(outfile)
        jldopen(outfile,"w") do f
            f["uoft"] = uoft
            f["toft"] = toft
        end
    end

    return (uoft,toft)
end



function test_timestep()
    todo = Dict{String,Bool}(
                             "tendency" =>           1,
                            )
    NFr = Float32
    if todo["tendency"]
        seed = 9678
        duration = 2.0 
        par = TBHParams{NFr}(dt=0.001)
        @show par
        sim = TBHSim(par, seed)
        u_init,dtu_init = copy.((sim.u,sim.dtu))
        e_init,dte_init = energy(sim), energy_tendency(sim)
        for it = 1:round(Integer, duration/par.dt)
            timestep!(sim, par)
        end
        u_fin,dtu_fin = copy.((sim.u,sim.dtu))
        e_fin,dte_fin = energy(sim), energy_tendency(sim)
        println("u_init, u_fin, dtu_init, dtu_fin")
        display(hcat(u_init, u_fin, dtu_init, dtu_fin))
        println("e_init, e_fin, dte_init, dte_fin")
        display([e_init,e_fin,dte_init,dte_fin]')
    end
end

    
