
using JLD2: jldopen, @load
using Infiltrator: @infiltrate
using Statistics: quantile, median, mean
using Printf: @sprintf
using CairoMakie
import Random
using StaticArrays: MVector

include("../../src/ModAlgEns.jl")
include("../../src/displayfuns.jl")

Base.@kwdef struct TBHParams{NFr<:Real} <: AbstractPhysicsParams
    kmax::Int64= 16
    dtstep::Rational{Int64} = 1//1000  
end

# -------- Clock logic ----------
struct Clock{Ngears}
    bases::NTuple{Ngears,Int64} 
    positions::MVector{Ngears,Int64}
end
function Clock(bases::NTuple{Ngears,Int64}) where Ngears 
    positions = MVector{Ngears,Int64}([0 for _=1:Ngears])
    return Clock{Ngears}(bases, positions)
end
function Clock(bases::NTuple{Ngears,Int64}, positions::NTuple{Ngears,Int64}) where Ngears
    return Clock{Ngears}(bases, MVector{Ngears,Int64}([positions...]))
end
function Clock(par::TBHParams)
    return Clock((typemax(Int64), par.dtstep_inv))
end
function addclocks!(A::Clock{Ngears}, B::Clock{Ngears}) where Ngears
    @assert all(A.bases .== B.bases)
    A.positions .+= B.positions
    carryoverflow!(A)
end
function incrementclock!(A::Clock{Ngears}) where Ngears
    A.positions[Ngears] += 1
    carryoverflow!(A)
end
function carryoverflow!(A::Clock{Ngears}) where Ngears
    for n = Ngears:-1:1
        overflow = A.positions[n] - (A.bases[n] - 1)
        if overflow >= 1
            if n == 1; error("Overflow!"); end
            A.positions[n-1] += div(overflow-1, A.bases[n]) + 1
            A.positions[n] = mod(overflow-1, A.bases[n]) 
        end
    end
end
function addclocks(A::Clock{Ngears}, B::Clock{Ngears}) where Ngears
    C = Clock(A.bases, A.positions)
    addclocks!(C, B)
    return C
end
function subtractclocks!(A::Clock{Ngears}, B::Clock{Ngears}) where Ngears
    @assert all(A.bases .== B.bases)
    A.positions .-= B.positions
    carryunderflow!(A)
end
function carryunderflow!(A::Clock{Ngears}) where Ngears
    for n = Ngears:-1:1
        if A.positions[n] < 0
            if n == 1; error("Underflow!"); end
            A.positions[n-1] -= div(-(A.positions[n]-1), A.bases[n]) + 1
            A.positions[n] = A.bases[n] - mod(-A.positions[n], A.bases[n])
        end
    end
end
function subtractclocks(A::Clock{Ngears}, B::Clock{Ngears}) where Ngears
    C = Clock(A.bases, A.positions)
    subtractclocks!(C, B)
    return C
end
# -----------------------------------------------------------

struct TBHFDIC{NFr<:Real} <: AbstractMemberFDIC
    clock_first_snap::Clock{2}
    Nstep_persnap::Integer 
    Nsnap::Integer # how many numerical timesteps per snapshot (a snapshot is a saved-out state) 
    init_cond_filepath::Union{Nothing,String}
    pert::Vector{NFr}
    history_filepath::String
end

function TBHFDIC(dtsnap::Rational{Int64}, , 
    
function strrep(tbhpar::TBHParams)
    s = @sprintf("K%d", tbhpar.kmax)
    return s
end

struct TBHSim{NFr<:Real}
    # All information needed to timestep 
    # State vector
    u::Vector{NFr}
    clock::Clock{2}
    # Tendency
    dtu::Vector{NFr}
    usq::Vector{NFr}
    # Scratch for Runge-Kutta 
    urks::Vector{Vector{NFr}}   
    usqrks::Vector{Vector{NFr}}  
    dturks::Vector{Vector{NFr}}
    usteprk::Vector{NFr} # the total accumulated 
    function TBHSim(par::TBHParams{NFr},clock_init::Clock{2}) where {NFr<:Real}
        u,dtu,usq,usteprk = ntuple(_->zeros(NFr,2*par.kmax+1), 4)
        urks,usqrks,dturks = ntuple(_->collect(map(_->zeros(NFr,2*par.kmax+1), 1:4)), 3)
        return new{NFr}(u,clock_init,dtu,usq,urks,usqrks,dturks,usteprk)
    end
end
function currenttime(sim::TBHSim,par::TBHParams{NFr}) where NFr<:Real
    return NFr(sim.clock.positions[1] + sim.clock.positions[2]/par.dtstep_inv)
end
function clockfloor(t::NFr, bases::NTuple{Ngears,Int64}, dt::NFr) where {NFr<:Real,Ngears<:Integer}
    C = Clock(bases) 
    tremain = t
    for n = 1:Ngears
        C.positions[n] = div(tremain, dts[n])
        tremain -= mod(tremain, dts[n])
    end
    return C
end
function clockfloor(t::NFr, par::TBHParams{NFr}) where NFr<:Real
    C = Clock(par)
    bases = (NFr(1.0), NFr(1/par.dtstep_inv))
    return clockfloor(t, bases)
end

function totaltimesteps(dclock::Clock{2})
    return dclock.bases[2]*dclock.positions[1] + dclock.positions[2]
end


function synchronize!(sim::TBHSim, par::TBHParams)
    tendency!(sim.dtu, sim.usq, sim.u, currenttime(sim, par), par.kmax)
end

function tendency!(dtu::Vector{NFr}, usq::Vector{NFr}, u::Vector{NFr}, t::NFr, kmax::Integer) where NFr<:Real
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
    t = currenttime(sim,par)
    dt = NFr(1/par.dtstep_inv)
    dthalf = dt/2
    tendency!(sim.dturks[1], sim.usqrks[1], sim.urks[1], t, par.kmax)
    sim.urks[2] .+= dthalf.*sim.dturks[1]
    tendency!(sim.dturks[2], sim.usqrks[2], sim.urks[2], t+dt/2, par.kmax)
    sim.urks[3] .+= dthalf.*sim.dturks[2]
    tendency!(sim.dturks[3], sim.usqrks[3], sim.urks[3], t+dt/2, par.kmax)
    sim.urks[4] .+= dt.*sim.dturks[3]
    tendency!(sim.dturks[4], sim.usqrks[4], sim.urks[4], t+dt, par.kmax)
    # Collect the total increment
    sim.usteprk .= (dt/6).*((sim.dturks[1] .+ sim.dturks[4]) .+ 2 .* (sim.dturks[2] .+ sim.dturks[3]))
    sim.u .+= sim.usteprk
    synchronize!(sim, par)
    incrementclock!(sim.clock)
end

function integrate(phpm::TBHParams, fdic::TBHFDIC)
    clock_init = Clock(phpm)
    clock_init.positions .= 
    sim = TBHSim(phpm)

function integrate!(sim::TBHSim{NFr}, par::TBHParams{NFr}; clock_first_snap::Clock{2}, Nsnap::Integer, Nstep_persnap::Integer, outfile::Ornt{String}=nothing) where {NFr<:Real}
    #println("Starting integration with Nsnap=$(Nsnap), Nstep_persnap=$(Nstep_persnap), total=$(Nsnap*Nstep_persnap)")
    Nstep_until_first_snap = totaltimesteps(subtractclocks(clock_first_snap, sim.clock))
    uoft = zeros(NFr, (2*par.kmax+1, Nsnap+1))
    cloft = zeros(Int64, (2,Nsnap+1))
    for itstep = 1:Nstep_until_first_snap
        timestep!(sim, par)
    end
    uoft[:,1] .= sim.u
    cloft[:,1] .= sim.clock.positions
    for itsnap = 2:(Nsnap+1)
        for itstep = 1:Nstep_persnap
            timestep!(sim, par)
        end
        uoft[:,itsnap] .= sim.u
        cloft[:,itsnap] .= sim.clock.positions
    end
    if !isnothing(outfile)
        jldopen(outfile,"w") do f
            f["uoft"] = uoft
            f["clockpositions"] = cloft
            f["clockbases"] = [sim.clock.bases...]
        end
    end
    #println("Ending integration with Nsnap=$(Nsnap), Nstep_persnap=$(Nstep_persnap), total=$(Nsnap*Nstep_persnap)")
    return (uoft,cloft)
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
    uoft,cloft,clockbases = jldopen(history_filepath, "r") do f
        return f["uoft"],f["clockpositions"],f["clockbases"]
    end
    NFr = eltype(uoft)
    toft = NFr.((cloft[1,:]*clockbases[2] .+ cloft[2,:])./clockbases[2])
    plot_hov_trace(uoft,toft,figure_filepath)
end

function plot_hov_trace(uoft::Matrix{NFr}, toft::Vector{NFr}, outfilepath::String; duration_plot::NFr=100, obsfun::Ornt{Function}=nothing, obsfunlims::Ornt{NTuple{2,NFr}}=nothing, x_target::NFr=pi) where NFr<:Real
    _,Nt = size(uoft)
    Nx = 251
    ugoft = spec2grid(uoft, Nx)
    uglimits = [-1,1].*maximum(abs.(ugoft))
    xs = collect(range(0, 2pi; length=Nx))

    # Local observable: u measured at a specific x (uatx)
    ix = argmin(abs.(xs .- x_target)) # location where the observable is measured 
    uatx = ugoft[ix,:]
    Rofu,Rlimits = let
        if isnothing(obsfun)
            Rofu = energy(uoft) 
            Rlimits = [0, 2*maximum(Rofu)]
        else
            Rofu = obsfun(uoft)
            if isnothing(obsfunlims)
                Rlimits = [minimum(Rofu), maximum(Rofu)]
            end
        end
        Rofu,Rlimits
    end
    thmax = theme_ax()
    xlimits = (0, 2pi)
    dt = toft[2]-toft[1]
    tlimits = (toft[1]-dt/2, min(toft[end],toft[1]+duration_plot)+dt/2)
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


function test_timestep()
    todo = Dict{String,Bool}(
                             "tendency" =>           1,
                            )
    NFr = Float32
    if todo["tendency"]
        seed = 9678
        rng = Random.MersenneTwister(seed)
        par = TBHParams{NFr}(dtstep_inv=1000)
        Ntout = 2*par.dtstep_inv
        @show par
        sim = TBHSim(par)
        sim.u[2:3] .= 0.5
        synchronize!(sim, par)
        u_init,dtu_init = copy.((sim.u,sim.dtu))
        e_init,dte_init = energy(sim), energy_tendency(sim)
        for it = 1:(duration*par.dtstep_inv)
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

    
