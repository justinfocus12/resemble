
using JLD2: jldopen, @load
using Infiltrator: @infiltrate
using Statistics: quantile, median, mean
using Printf: @sprintf
using CairoMakie
import Random

include("../../src/ModAlgEns.jl")
include("../../src/displayfuns.jl")

Base.@kwdef struct TBHParams{NFr<:Real} <: AbstractPhysicsParams
    kmax::Integer = 16
    dtinv::Integer = 1000  # how many numerical timesteps per physical time unit. 
    #Ndtperout::Integer = 5 # how many numerical timesteps per output (which is the timestep recognized by the Ensemble object). # TODO consider whhether this parameter should be a property of the Ensemble rather than the physical model 
end


struct TBHFDIC{NFr<:Real} <: AbstractMemberFDIC
    istep_init::Integer # physical time = itstep_init / tbhpar.dtinv
    Nstep_perout::Integer 
    Ntout::Integer
    init_cond_filepath::Union{Nothing,String}
    pert::Vector{NFr}
    history_filepath::String
end
    
function strrep(tbhpar::TBHParams)
    s = @sprintf("K%d", tbhpar.kmax)
    return s
end

struct TBHSim{NFr<:Real,NFt<:Integer}
    # All information needed to timestep 
    # State vector
    u::Vector{NFr}
    istep::Ref{NFt} # physical time divided by the numerical timestep 
    # Tendency
    dtu::Vector{NFr}
    usq::Vector{NFr}
    # Scratch for Runge-Kutta 
    urks::Vector{Vector{NFr}}   
    usqrks::Vector{Vector{NFr}}  
    dturks::Vector{Vector{NFr}}
    usteprk::Vector{NFr} # the total accumulated 
    function TBHSim(par::TBHParams{NFr},istep_init::NFt) where {NFr<:Real,NFt<:Integer}
        u,dtu,usq,usteprk = ntuple(_->zeros(NFr,2*par.kmax+1), 4)
        urks,usqrks,dturks = ntuple(_->collect(map(_->zeros(NFr,2*par.kmax+1), 1:4)), 3)
        return new{NFr,NFt}(u,Ref(istep_init),dtu,usq,urks,usqrks,dturks,usteprk)
    end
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
    # TODO allow explicit time dependence by appending sim.istep/par.dtinv to the argument list to tendency! 
    sim.usqrks[1] .= sim.urks[1].^2
    tendency!(sim.dturks[1], sim.usqrks[1], sim.urks[1], par.kmax)
    sim.urks[2] .+= (1/(2*par.dtinv)).*sim.dturks[1]
    sim.usqrks[2] .= sim.urks[2].^2
    tendency!(sim.dturks[2], sim.usqrks[2], sim.urks[2], par.kmax)
    sim.urks[3] .+= (1/(2*par.dtinv)).*sim.dturks[2]
    sim.usqrks[3] .= sim.urks[3].^2
    tendency!(sim.dturks[3], sim.usqrks[3], sim.urks[3], par.kmax)
    sim.urks[4] .+= (1/par.dtinv).*sim.dturks[3]
    sim.usqrks[4] .= sim.urks[4].^2
    tendency!(sim.dturks[4], sim.usqrks[4], sim.urks[4], par.kmax)
    # Collect the total increment
    sim.usteprk .= 0
    for (i,coef) in enumerate([1,2,2,1])
        sim.usteprk .+= coef.*sim.dturks[i]
    end
    sim.usteprk .*= (1/(6*par.dtinv))
    sim.u .+= sim.usteprk
    synchronize!(sim, par)
    sim.istep[] += 1
end

# ------------- begin Observables -----------------
function trajectorize(F::Function)
    # F: vector -> scalar
    G = V->mapslices(F, V; dims=1)[1,:]
end
function meansquare(u::Vector{NFr}) where NFr<:Real
    return u[1]^2 .+ 2*sum(abs2.(u[2:end]))
end
function meansquare(uoft::Matrix{NFr}) where NFr<:Real
    return mapslices(meansquare, uoft; dims=1)[1,:]
end
function energy(u::Union{Vector{NFr},Matrix{NFr}}) where NFr<:Real
    return meansquare(u)/2
end
function energy(sim::TBHSim)
    return energy(sim.u)
end
function energy_tendency(sim) return sim.u[1]*sim.dtu[1] .+ 2*sum(sim.u[2:end] .* sim.dtu[2:end])
end
function spec2gridpoint(u::Vector{NFr}, x::NFr) where {NFr<:Real}
    # x between 0 and 2pi 
    kmax = div(length(u), 2)
    uatx = u[1] + 2*(sum(u[2:kmax+1].*cos.((1:kmax).*x)) - sum(u[(kmax+2):(2*kmax+1)].*sin.((1:kmax).*x)))
    return uatx
end

function spec2grid(u::Vector{NFr}, Nx::Integer) where NFr<:Real
    kmax = div(length(u), 2)
    ug = zeros(NFr, Nx)
    ug .+= u[1]
    xs = collect(range(0, 2pi; length=Nx))
    for k = 1:kmax
        ug .+= 2 * (u[k+1].*cos.(k.*xs) .- u[k+kmax+1].*sin.(k.*xs))
    end
    return ug
end

function spec2grid(uhist::Matrix{NF}, Nx::Integer) where NF<:Real
    return mapslices(u->spec2grid(u,Nx), uhist; dims=1) 
end

#
# ------------- end Observables -----------------------------
#
# -------------- begin plotting ----------------------------
#
function plot_hov_trace(history_filepath::String, figure_filepath::String)
    uoft,toft = jldopen(history_filepath, "r") do f
        return f["uoft"],f["toft"]
    end
    plot_hov_trace(uoft,toft,figure_filepath)
end

function plot_hov_trace(uoft::Matrix{NFr}, toft::Vector{NFr}, outfilepath::String; obsfun::Ornt{Function}=nothing, x_target::NFr=pi) where NFr<:Real
    _,Nt = size(uoft)
    Nx = 251
    ugoft = spec2grid(uoft, Nx)
    uglimits = [-1,1].*maximum(abs.(ugoft))
    xs = collect(range(0, 2pi; length=Nx))

    # Local observable: u measured at a specific x (uatx)
    ix = argmin(abs.(xs .- x_target)) # location where the observable is measured 
    uatx = ugoft[ix,:]
    Rofu = (isnothing(obsfun) ? energy : obsfun)(uoft)
    Rlimits = [minimum(Rofu), maximum(Rofu)]

    thmax = theme_ax()
    xlimits = (0, 2pi)
    dt = toft[2]-toft[1]
    tlimits = (toft[1]-dt/2, min(toft[end],toft[1]+100)+dt/2)
    fig = Figure(size=(600,300))
    lout = fig[1,1] = GridLayout()

    axhov = Axis(lout[1,1]; thmax..., xticklabelsvisible=false, ylabel="𝑥", yticks=([0,pi,2pi], ["0","π", "2π"]), limits=(tlimits,xlimits), title="𝑢(𝑥,𝑡)")
    heatmap!(axhov, toft, xs, ugoft'; colormap=:coolwarm, colorrange=uglimits)
    hlines!(axhov, xs[ix]; color=:black, linestyle=(:dash,:dense))

    axmean = Axis(lout[1,2]; thmax..., xlabel="⟨𝑢⟩", ylabel="𝑥", ylabelvisible=false, yticklabelsvisible=false, limits=(tuple(uglimits...),xlimits))
    #band!(axmean, Point2f.(map(q->mapslices(u->quantile(u,q), ugoft; dims=2)[:,1], (0.25, 0.75)))...; color=:grey79, )
    lines!(axmean, mean(ugoft; dims=2)[:,1], xs; color=:black)

    utickvalues = [uglimits[1], 0, uglimits[2]]
    uticklabels = (uval->@sprintf("%.1f", uval)).(utickvalues)
    axuatx = Axis(lout[2,1]; thmax..., ylabel="𝑢(π,𝑡)", xlabel="𝑡", limits=(tlimits, tuple(uglimits...)), yticks=(utickvalues, uticklabels), xlabelvisible=false, xticklabelsvisible=false)
    lines!(axuatx, toft, uatx; color=:black)

    Rtickvalues = [Rlimits[1],(Rlimits[1]+Rlimits[2])/2, Rlimits[2]]
    Rticklabels = (R->@sprintf("%.1f", R)).(Rtickvalues)
    axRofu = Axis(lout[3,1]; thmax..., ylabel="𝑅[𝑢](𝑡)", xlabel="𝑡", limits=(tlimits, tuple(Rlimits...)), yticks=(Rtickvalues, Rticklabels), )
    lines!(axRofu, toft, Rofu; color=:black)

    linkxaxes!(axhov, axuatx, axRofu)
    linkyaxes!(axhov, axmean)
    rowsize!(lout, 1, Relative(2/4))
    rowsize!(lout, 2, Relative(1/4))
    rowsize!(lout, 3, Relative(1/4))
    colsize!(lout, 1, Relative(4/5))
    rowgap!(lout, 1, 10)
    rowgap!(lout, 2, 0)
    save(outfilepath, fig)
end
#
# -------------- end plotting ------------------------------
function integrate!(sim::TBHSim{NFr}, par::TBHParams{NFr}; Ntout::Integer, Nstep_perout::Integer, outfile::Ornt{String}=nothing, istep_init::Ornt{Integer}=nothing) where NFr<:Real
    uoft = zeros(NFr, (2*par.kmax+1, Ntout))
    uoft[:,1] .= sim.u
    if isnothing(istep_init); istep_init = sim.istep[]; end
    for it_out = 2:Ntout
        for it_step = 1:Nstep_perout
            timestep!(sim, par)
        end
        uoft[:,it_out] .= sim.u
    end
    isteps = istep_init .+ Nstep_perout.*collect(0:Ntout-1)
    if !isnothing(outfile)
        jldopen(outfile,"w") do f
            f["uoft"] = uoft
            f["isteps"] = isteps
        end
    end

    return (uoft,isteps)
end



function test_timestep()
    todo = Dict{String,Bool}(
                             "tendency" =>           1,
                            )
    NFr = Float32
    if todo["tendency"]
        seed = 9678
        rng = Random.MersenneTwister(seed)
        par = TBHParams{NFr}(dtinv=1000)
        Ntout = 2*par.dtinv
        @show par
        sim = TBHSim(par)
        sim.u[2:3] .= 0.5
        synchronize!(sim, par)
        u_init,dtu_init = copy.((sim.u,sim.dtu))
        e_init,dte_init = energy(sim), energy_tendency(sim)
        for it = 1:(duration*par.dtinv)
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

    
