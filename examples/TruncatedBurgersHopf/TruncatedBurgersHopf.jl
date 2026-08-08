# TODO Decouple this from Resemble; see if we can disentangle these few functions  
#import Resemble
using Printf: @sprintf
using Infiltrator: @infiltrate
using Statistics: quantile, median, mean
import Random
using JLD2: jldopen
using CairoMakie

import Enzyme as Enz



Base.@kwdef struct TBHParams{NFr} #<: Resemble.AbstractPhysicsParams{NFr}
    kmax::Int64 = 16
    dtstep_default::Rational{Int64} = 1//480
end


function slug(tbhpm::TBHParams); return @sprintf("K%d", tbhpm.kmax); end
struct TBHSim{NFr<:Real}
    # All information needed to timestep 
    # State vector
    u::Vector{NFr}
    t::Ref{NFr}
    # Tendency
    dtu::Vector{NFr}
    usq::Vector{NFr}
    # Scratch for Runge-Kutta 
    urks::Vector{Vector{NFr}}   
    usqrks::Vector{Vector{NFr}}  
    dturks::Vector{Vector{NFr}}
    usteprk::Vector{NFr} # the total accumulated 
    function TBHSim(tbhpm::TBHParams{NFr}) where {NFr<:Real}
        u,dtu,usq,usteprk = ntuple(_->zeros(NFr,2*tbhpm.kmax+1), 4)
        urks,usqrks,dturks = ntuple(_->collect(map(_->zeros(NFr,2*tbhpm.kmax+1), 1:4)), 3)
        t = Ref{NFr}(0)
        return new{NFr}(u,t,dtu,usq,urks,usqrks,dturks,usteprk)
    end
end

function synchronize!(sim::TBHSim, tbhpm::TBHParams)
    # Make sure all scratch fields are consistent with each other 
    tendency!(sim.dtu, sim.usq, sim.u, sim.t[], tbhpm.kmax)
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
    # Manually convolve u with itself toget the u^2 array  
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
    dture .= (1/2) .* NFr.(1:kmax) .* usqim
    dtuim .= -(1/2) .* NFr.(1:kmax) .* usqre
    return
end

function square(u::AbstractVector{NFr}) where NFr<:Real
    kmax = div(length(u), 2)
    u0 = @view(u[1:1])
    ure = @view(u[2:(kmax+1)])
    uim = @view(u[(kmax+2):(2*kmax+1)])
    usq = zeros(NFr, 2*kmax+1)
    usq0 = @view(usq[1:1])
    usqre = @view(usq[2:(kmax+1)])
    usqim = @view(usq[(kmax+2):(2*kmax+1)])
    # Manually convolve u with itself toget the u^2 array  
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
    return usq
end
    

function convolve(u::AbstractVector{NFr}, v::AbstractVector{NFr}) where NFr<:Real
    kmax = div(length(u),2)
    @assert length(u) == length(v) == 2*kmax+1
    u0 = @view(u[1])
    ure = @view(u[2:(kmax+1)])
    uim = @view(u[(kmax+2):(2*kmax+1)])
    v0 = @view(v[1])
    vre = @view(v[2:(kmax+1)])
    vim = @view(v[(kmax+2):(2*kmax+1)])
    w = zeros(NFr,2*kmax+1)
    w0 = @view(w[1])
    wre = @view(w[2:(kmax+1)])
    wim = @view(w[(kmax+2):(2*kmax+1)])
    w0[] = u0[]*v0[] + 2*(sum(ure.*vre) + sum(uim.*vim))
    for k = 1:kmax
        wre[k] += u0[]*vre[k] + ure[k]*v0[]
        wim[k] += u0[]*vim[k] + uim[k]*v0[]
        for m = (k+1):kmax
            wre[k] += ure[m]*vre[m-k] + uim[m]*vim[m-k]
            wim[k] += -ure[m]*vim[m-k] + uim[m]*vre[m-k]
        end
        for m = 1:(k-1)
            wre[k] += ure[m]*vre[k-m] - uim[m]*vim[k-m]
            wim[k] += ure[m]*vim[k-m] + uim[m]*vre[k-m]
        end
        for m = 1:(kmax-k)
            wre[k] += ure[m]*vre[k+m] + uim[m]*vim[k+m]
            wim[k] += ure[m]*vim[k+m] - uim[m]*vre[k+m]
        end
    end
    return w
end

function test_convolve()
    rng = Random.MersenneTwister(3110)
    NFr = Float32

    uk = Random.rand(rng, Complex{NFr}, 21)
    uk[1] = real(uk[1])
    vk = Random.rand(rng, Complex{NFr}, 21)
    vk[1] = real(vk[1])
    kmax = length(uk) - 1
    uk[(div(kmax,2)-1):end] .= 0
    vk[(div(kmax,2)-1):end] .= 0
    #vk = Random.rand(rng, Complex{NFr}, kmax+1)
    #vk[1] = real(vk[1])

    Nx = 16
    xs = NFr.(collect(range(0, 2pi; length=Nx+1))[1:Nx])
    @show xs
    ux = spec2gridpoint.(Ref(uk), xs)
    vx = spec2gridpoint.(Ref(vk), xs)
    @show ux
    @show vx
    uvg1 = ux.*vx

    uvreim = convolve(
                   vcat(real(uk[1]), real.(uk[2:kmax+1]), imag.(uk[2:kmax+1])),
                   vcat(real(vk[1]), real.(vk[2:kmax+1]), imag.(vk[2:kmax+1])),
                  )
    @show uvreim
    uvg2 = spec2gridpoint.(Ref(uvreim), xs)
    display(hcat(uvg1,uvg2))
end

function timestep!(sim::TBHSim{NFr}, tbhpm::TBHParams{NFr}, dt::NFr) where NFr<:Real
    for i=1:4
        copyto!(sim.urks[i], sim.u)
    end
    dthalf = dt/2
    tendency!(sim.dturks[1], sim.usqrks[1], sim.urks[1], sim.t[], tbhpm.kmax)
    sim.urks[2] .+= dthalf.*sim.dturks[1]
    tendency!(sim.dturks[2], sim.usqrks[2], sim.urks[2], sim.t[]+dthalf, tbhpm.kmax)
    sim.urks[3] .+= dthalf.*sim.dturks[2]
    tendency!(sim.dturks[3], sim.usqrks[3], sim.urks[3], sim.t[]+dthalf, tbhpm.kmax)
    sim.urks[4] .+= dt.*sim.dturks[3]
    tendency!(sim.dturks[4], sim.usqrks[4], sim.urks[4], sim.t[]+dt, tbhpm.kmax)
    # Collect the total increment
    sim.usteprk .= (dt/6).*((sim.dturks[1] .+ sim.dturks[4]) .+ 2 .* (sim.dturks[2] .+ sim.dturks[3]))
    sim.u .+= sim.usteprk
    sim.t[] += dt
    synchronize!(sim, tbhpm)
end

function integrate_and_observe!(usnaps::Matrix{NFr}, Rfun::Function, u_init::Vector{NFr}, t_init::NFr, dt::NFr, Nstep_persnap::Int64, step_first_snap::Int64, tbhpm::TBHParams{NFr}) where NFr<:Real
    sim = TBHSim(tbhpm)
    sim.t[] = t_init
    sim.u .= u_init
    Nsnap = size(usnaps, 2)
    Rsnaps = zeros(NFr, Nsnap)
    Nstep = step_first_snap + Nstep_persnap*(Nsnap-1)
    i_snap = 1
    if step_first_snap == 0
        usnaps[:,i_snap] .= sim.u
        Rsnaps[i_snap] = Rfun(sim.u)
        i_snap += 1
    end
    for i_step = 1:Nstep
        timestep!(sim, tbhpm, dt)
        if mod(i_step-step_first_snap, Nstep_persnap) == 0
            usnaps[:,i_snap] .= sim.u
            Rsnaps[i_snap] = Rfun(sim.u)
            i_snap += 1
        end
    end
    return Rsnaps,sim
end
    

function integrate(u_init::Vector{NFr}, t_init::NFr, dt::NFr, Nstep::Int64, Nstep_persnap::Int64, step_first_snap::Int64, tbhpm::TBHParams{NFr}) where NFr<:Real
    # This function should be made diferentiable 
    
    # Initialize the simulation
    sim = TBHSim(tbhpm)
    sim.t[] = t_init
    sim.u .= u_init

    # Determine the snapshot contributions ahead of time 
    Nsnap = div(Nstep-step_first_snap, Nstep_persnap) + 1
    usnaps = zeros(NFr,(2*tbhpm.kmax+1, Nsnap))
    i_snap = 1
    if step_first_snap == 0
        usnaps[:,i_snap] .= sim.u
        i_snap += 1
    end
    for i_step = 1:Nstep
        timestep!(sim, tbhpm, dt)
        if mod(i_step-step_first_snap, Nstep_persnap) == 0
            usnaps[:,i_snap] .= sim.u
            i_snap += 1
        end
    end
    return sim,usnaps
end

# ------------- begin Observables -----------------
function trajectorize(F::Function)
    # F: vector -> scalar
    G = V->mapslices(F, V; dims=1)[1,:]
    return G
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
function energy_tendency(sim); return sim.u[1]*sim.dtu[1] .+ 2*sum(sim.u[2:end] .* sim.dtu[2:end]); end

function meancube(u::Vector{NFr}) where NFr<:Real
    # This is the Hamiltonian for the system
    u3 = convolve(u,convolve(u,u))
    return u3[1]
end

function spec2gridpoint(u::Vector{Complex{NFr}}, x::NFr) where {NFr<:Real}
    kmax = length(u)-1
    ux = real(u[1])
    for k = 1:kmax
        ux += 2*real(u[k+1] * exp(1im * k * x))
    end
    return ux
end

function spec2gridpoint(u::Vector{NFr}, x::NFr) where {NFr<:Real}
    # x between 0 and 2pi 
    kmax = div(length(u), 2)
    uatx = u[1] + 2*(sum(u[2:kmax+1].*cos.((1:kmax).*x)) - sum(u[(kmax+2):(2*kmax+1)].*sin.((1:kmax).*x)))
    return uatx
end
function spec2gridpoint(u::Matrix{NFr}, x::NFr) where NFr<:Real
    kmax = div(size(u,1), 2)
    uatx = u[1,:] .+ 2 .* (
                           cos.((1:kmax).*x)' * u[2:kmax+1,:] 
                           - sin.((1:kmax).*x)' * u[(kmax+2):(2*kmax+1),:]
                          )[1,:]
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

function spec2grid(usnaps::Matrix{NF}, Nx::Integer) where NF<:Real
    return mapslices(u->spec2grid(u,Nx), usnaps; dims=1) 
end

#
# ------------- end Observables -----------------------------
#
# -------------- begin plotting ----------------------------
#
function plot_hov_trace(history_filepath::String, figure_filepath::String; kwargs...)
    usnaps,tsnaps = jldopen(history_filepath, "r") do f
        return f["usnaps"],f["tsnaps"]
    end
    plot_hov_trace(usnaps,tsnaps,figure_filepath; kwargs...)
end

function plot_hovmoller(history_filepath::String, figure_filepath::String; kwargs...)
    usnaps,tsnaps = jldopen(history_filepath, "r") do f
        return f["usnaps"],f["tsnaps"]
    end
    plot_hovmoller(usnaps,tsnaps,figure_filepath; kwargs...)
end
function theme_legend()
    thmleg = (;
              titlesize=12, labelsize=10,
              labelfont="Menlo", titlefont="Menlo",
              framevisible=false,
             )
    return thmleg
end

function theme_ax()
    thmax = (;
             xlabelsize=10, ylabelsize=10, titlesize=12,
             xticklabelsize=8, yticklabelsize=8, 
             xlabelfont="Menlo", xticklabelfont="Menlo", ylabelfont="Menlo", yticklabelfont="Menlo", titlefont="Menlo",
             xgridvisible=false, ygridvisible=false,
            )
    return thmax
end
function plot_hovmoller(usnaps::Matrix{NFr}, tsnaps::Vector{Rational{Int64}}, outfilepath::String; duration_plot=20.0,) where NFr<:Real
    _,Nt = size(usnaps)
    Nx = 251
    ugsnaps = spec2grid(usnaps, Nx)
    uglimits = [-1,1].*maximum(abs.(ugsnaps))
    xs = collect(range(0, 2pi; length=Nx))

    thmax = theme_ax()
    xlimits = (0, 2pi)
    dt = tsnaps[2]-tsnaps[1]
    tlimits = (tsnaps[1]-dt/2, min(tsnaps[end],tsnaps[1]+duration_plot)+dt/2)
    fig = Figure(size=(300+15*(tlimits[2]-tlimits[1]),250))
    lout = fig[1,1] = GridLayout()

    axhov = Axis(lout[1,1]; thmax..., xticklabelsvisible=false, ylabel="𝑥", yticks=([0,pi,2pi], ["0","π", "2π"]), limits=(tlimits,xlimits), title="𝑢(𝑥,𝑡)")
    hm = heatmap!(axhov, tsnaps, xs, ugsnaps'; colormap=:coolwarm, colorrange=uglimits)
    cb = Colorbar(lout[1,2], hm)

    colsize!(lout, 1, Relative(9/10))
    save(outfilepath, fig)
end

function plot_hov_trace(usnaps::Matrix{NFr}, tsnaps::Vector{NFr}, outfilepath::String; duration_plot=100.0, obsfun=nothing, obsfunlims=nothing, obsfunlabel="⟨(½)𝑢(π,𝑡)²⟩", x_target=pi) where NFr<:Real
    _,Nt = size(usnaps)
    Nx = 251
    ugsnaps = spec2grid(usnaps, Nx)
    uglimits = [-1,1].*maximum(abs.(ugsnaps))
    xs = collect(range(0, 2pi; length=Nx))

    # Local observable: u measured at a specific x (uatx)
    ix = argmin(abs.(xs .- x_target)) # location where the observable is measured 
    uatx = ugsnaps[ix,:]
    Rofu,Rlimits = let
        if isnothing(obsfun)
            Rofu = energy(usnaps) 
            Rlimits = [0, 2*maximum(abs.(Rofu))]
        else
            Rofu = trajectorize(obsfun)(usnaps)
            Rlimits = (isnothing(obsfunlims) ? extrema(Rofu) : obsfunlims)
        end
        Rofu,Rlimits
    end
    thmax = theme_ax()
    xlimits = (0, 2pi)
    dt = tsnaps[2]-tsnaps[1]
    tlimits = (tsnaps[1]-dt/2, min(tsnaps[end],tsnaps[1]+duration_plot)+dt/2)
    fig = Figure(size=(300+15*(tlimits[2]-tlimits[1]),300))
    lout = fig[1,1] = GridLayout()

    axhov = Axis(lout[1,1]; thmax..., xticklabelsvisible=false, ylabel="𝑥", yticks=([0,pi,2pi], ["0","π", "2π"]), limits=(tlimits,xlimits), title="𝑢(𝑥,𝑡)")
    heatmap!(axhov, tsnaps, xs, ugsnaps'; colormap=:coolwarm, colorrange=uglimits)
    hlines!(axhov, xs[ix]; color=:black, linestyle=(:dash,:dense))

    axmean = Axis(lout[1,2]; thmax..., xlabel="⟨𝑢⟩", ylabel="𝑥", ylabelvisible=false, yticklabelsvisible=false, limits=(tuple(uglimits...),xlimits))
    #band!(axmean, Point2f.(map(q->mapslices(u->quantile(u,q), ugsnaps; dims=2)[:,1], (0.25, 0.75)))...; color=:grey79, )
    lines!(axmean, mean(ugsnaps; dims=2)[:,1], xs; color=:black)

    utickvalues = [uglimits[1], 0, uglimits[2]]
    uticklabels = (uval->@sprintf("%.1f", uval)).(utickvalues)
    axuatx = Axis(lout[2,1]; thmax..., ylabel="𝑢(π,𝑡)", ylabelrotation=0, xlabel="𝑡", limits=(tlimits, tuple(uglimits...)), yticks=(utickvalues, uticklabels), xlabelvisible=false, xticklabelsvisible=false)
    lines!(axuatx, tsnaps, uatx; color=:black)

    Rtickvalues = [Rlimits[1],(Rlimits[1]+Rlimits[2])/2, Rlimits[2]]
    Rticklabels = (R->@sprintf("%.1f", R)).(Rtickvalues)
    axRofu = Axis(lout[3,1]; thmax..., ylabel=obsfunlabel, ylabelrotation=0, xlabel="𝑡", limits=(tlimits, tuple(Rlimits...)), yticks=(Rtickvalues, Rticklabels), )
    lines!(axRofu, tsnaps, Rofu; color=:black)

    linkxaxes!(axhov, axuatx, axRofu)
    linkyaxes!(axhov, axmean)
    rowsize!(lout, 1, Relative(2/4))
    rowsize!(lout, 2, Relative(1/4))
    rowsize!(lout, 3, Relative(1/4))
    colsize!(lout, 1, Relative(4/5))
    rowgap!(lout, 1, 3)
    rowgap!(lout, 2, 0)
    save(outfilepath, fig)
end
#
# -------------- end plotting ------------------------------


function simpert(du2::NFr) where NFr<:Real
    tbhpm = TBHParams{NFr}(kmax=2)
    Nsnap = Int64(1/tbhpm.dtstep_default)
    dt = NFr(tbhpm.dtstep_default)
    sim = TBHSim(tbhpm)
    sim.u[2] += du2
    synchronize!(sim, tbhpm)
    for it = 1:(Nsnap-1)
        timestep!(sim, tbhpm, dt)
    end
    return sim.u
end

function test_timestep(seed::Int64=3910)
    todo = Dict{String,Bool}(
                             "tendency" =>           0,
                             "diff_tendency" =>      1,
                            )
    NFr = Float32
    if todo["tendency"]
        rng = Random.MersenneTwister(seed)
        tbhpm = TBHParams{NFr}()
        Nsnap = Int64(1/tbhpm.dtstep_default)
        dt = NFr(tbhpm.dtstep_default)
        sim = TBHSim(tbhpm)
        Random.rand!(rng, @view(sim.u[2:3]))
        synchronize!(sim, tbhpm)
        u_init,dtu_init = deepcopy.((sim.u,sim.dtu))
        e_init,dte_init = energy(sim), energy_tendency(sim)
        for it = 1:(Nsnap-1)
            timestep!(sim, tbhpm, dt)
        end
        u_fin,dtu_fin = deepcopy.((sim.u,sim.dtu))
        e_fin,dte_fin = energy(sim), energy_tendency(sim)
        println("u_init, u_fin, dtu_init, dtu_fin")
        display(hcat(u_init, u_fin, dtu_init, dtu_fin))
        println("e_init, e_fin, dte_init, dte_fin")
        display([e_init,e_fin,dte_init,dte_fin]')
    end

    if todo["diff_tendency"]
        v2,dv2 = NFr(0.1),NFr(0.001)
        use_Enz = Bool(1)
        dv,v = let
            if use_Enz
                Enz.autodiff(Enz.ForwardWithPrimal, Enz.Const(simpert), Enz.Duplicated(v2,dv2))
            else
                v = simpert(v2)
                dv = simpert(v2+dv2) .- v
                dv,v
            end
        end
        println("v' = ")
        display(v')
        println("dv' = ")
        display(dv')
        println("maxabsdv = $(maximum(abs.(dv)))")
    end
end


