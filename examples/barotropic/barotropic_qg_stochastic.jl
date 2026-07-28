import SparseArrays as SA
import Printf
import Random
import StatsBase as SB
import LinearAlgebra as LA
import JLD2
#import NPZ
import FFTW
using CairoMakie
using CairoMakie.Colors

struct ConfigPhysics
    xmin::Float64 # domain left boundary
    ymin::Float64 # domain right boundary
    Lx::Float64 # domain zonal size
    Ly::Float64 # domain meridional extent
    r::Float64 # Ekman damping 
    nu::Float64 # hyperviscosity
    Kf::Float64 # forcing wavenumber center
    dKf::Float64 # forcing wavenumber half-width
    epsilon::Float64 # energy injection
    beta::Float64 # meridional gradient of coriolis parameter
    include_nonlinear::Bool # for debugging
    abbrv_symbols::Vector{Symbol} # for the label 
end

function ConfigPhysics(;
        xmin::Float64 = 0.0,
        ymin::Float64 = 0.0,
        Lx::Float64 = 2*pi,
        Ly::Float64 = 2*pi,
        r::Float64 = 0.01,
        nu::Float64 = 1.19e-6,
        Kf::Float64 = 10.0,
        dKf::Float64 = 1.0,
        epsilon::Float64 = 8.4e-6,
        beta::Float64 = 10.0,
        include_nonlinear::Bool = true,
    )
    abbrv_symbols = [:r,:nu,:Kf,:dKf,:beta,:epsilon]
    return ConfigPhysics(xmin,ymin,Lx,Ly,r,nu,Kf,dKf,epsilon,beta,include_nonlinear,abbrv_symbols)
end

function abbreviate_config_numbers(cfg)
    fns = cfg.abbrv_symbols
    abbrvs = Vector{String}([])
    for fn = fns
        val = getfield(cfg, fn)
        if isa(val,Union{Bool,Int64})
            fmt = "%d"
        else
            if val == 0
                fmt = "%d"
            elseif 0.1 <= val <= 10
                fmt = "%.1f"
            elseif 10 < val <= 100
                fmt = "%d"
            else
                fmt = "%.1e"
            end
        end
        push!(abbrvs, Printf.format(Printf.Format("_" * String(fn) * fmt), val))
    end
    s = replace(reduce(*, abbrvs), "."=>"p")
    return s
end
        



struct ConfigNumerics
    dt::Float64
    dt_save::Float64
    dt_print::Float64
    Kx::Int64 # Max resolved zonal wavenumber
    Ky::Int64 # Max resolved meridional wavenumber
    Nx::Int64 # Max resolved zonal wavenumber
    Ny::Int64 # Max resolved meridional wavenumber
    abbrv_symbols::Vector{Symbol}
end

function ConfigNumerics(;
        dt::Float64 = 0.025,
        dt_save::Float64 = 0.1,
        dt_print::Float64 = 1.0,
        Kx::Int64 = 84,
        Ky::Int64 = 84,
        Nx::Int64 = 128,
        Ny::Int64 = 128,
    )
    abbrv_symbols = [:dt,:Kx,:Ky,:Nx,:Ny]
    return ConfigNumerics(dt,dt_save,dt_print,Kx,Ky,Nx,Ny,abbrv_symbols)
end


mutable struct State
    t::Float64
    s_h::Matrix{ComplexF64} # streamfunction
    u_h::Matrix{ComplexF64} # zonal velocity
    v_h::Matrix{ComplexF64} # meridional velocity
    z_h::Matrix{ComplexF64} # relative vorticity
    z_x_h::Matrix{ComplexF64} # relative vorticity
    z_y_h::Matrix{ComplexF64} # relative vorticity
    sdot_h::Matrix{ComplexF64} # streamfunction tendency
    J_h::Matrix{ComplexF64}
    s::Matrix{ComplexF64}
    u::Matrix{ComplexF64}
    v::Matrix{ComplexF64}
    z::Matrix{ComplexF64}
    z_x::Matrix{ComplexF64} 
    z_y::Matrix{ComplexF64} 
    sdot::Matrix{ComplexF64} # streamfunction tendency
    J::Matrix{ComplexF64}
    # Tracer
    c::Matrix{Float64} 
end


mutable struct StateHistory
    t::Vector{Float64}
    s::Array{Float64,3} 
    c::Array{Float64,3}
    f::Array{Float64,3}
end

struct ConstantOperators
    xgrid::Vector{Float64}
    ygrid::Vector{Float64}
    kxgrid::Vector{Float64}
    kygrid::Vector{Float64}
    kxgrid_phys::Vector{Float64}
    kygrid_phys::Vector{Float64}

    Dx::Matrix{ComplexF64}
    Dy::Matrix{ComplexF64}
    Dxx::Matrix{ComplexF64}
    Dyy::Matrix{ComplexF64}
    Lap::Matrix{ComplexF64}
    Lap2::Matrix{ComplexF64}
    Lapinv::Matrix{ComplexF64}
    DxLap::Matrix{ComplexF64}
    DyLap::Matrix{ComplexF64}
    fftplan::FFTW.Plan
    ifftplan::FFTW.Plan
end

function build_grid_1d(xmin,Lx,Nx)
    xgrid = xmin .+ collect(range(0,Lx,length=Nx+1)[1:end-1])
    return xgrid
end

function build_fourier_grid_1d(x)
    Nx = length(x)
    kx = zeros(Int64,Nx)
    dx = x[2] - x[1]
    Lx = Nx*dx
    kx[1:div(Nx,2)+1] .= 0:div(Nx,2)
    kx[div(Nx,2)+2:Nx] .= -(Nx-div(Nx,2)-1):-1
    kx_phys = kx*2*pi/Lx
    return (kx,kx_phys)
end


function ConstantOperators(
        cfgphys::ConfigPhysics,
        cfgnum::ConfigNumerics,
    )
    xmin,ymin,Lx,Ly = collect(getfield(cfgphys,symbol) for symbol in (:xmin,:ymin,:Lx,:Ly))
    Kx,Ky,Nx,Ny,dt = collect(getfield(cfgnum,symbol) for symbol in (:Kx,:Ky,:Nx,:Ny,:dt))
    xgrid = build_grid_1d(xmin,Lx,Nx)
    ygrid = build_grid_1d(ymin,Ly,Ny)
    kxgrid,kxgrid_phys = build_fourier_grid_1d(xgrid)
    kygrid,kygrid_phys = build_fourier_grid_1d(ygrid)
    Dx = broadcast(*, 1im*kxgrid_phys, ones(Float64, Ny)')
    Dy = broadcast(*, ones(Float64, Nx), 1im*(kygrid_phys'))
    Dxx = Dx.^2
    Dyy = Dy.^2
    Lap = Dxx + Dyy
    Lap2 = Lap.^2
    Lapinv = 1.0*(Lap .!= 0) ./ replace(Lap, 0=>1)
    DxLap = Dx .* Lap
    DyLap = Dy .* Lap
    fftplan = FFTW.plan_fft(zeros((Nx,Ny)), [1,2])
    ifftplan = FFTW.plan_ifft(zeros((Nx,Ny)), [1,2])
    return ConstantOperators(xgrid,ygrid,kxgrid,kygrid,kxgrid_phys,kygrid_phys,Dx,Dy,Dxx,Dyy,Lap,Lap2,Lapinv,DxLap,DyLap,fftplan,ifftplan)
end




function complete_state!(
    state::State,
    cfgnum::ConfigNumerics,
    cfgphys::ConfigPhysics,
    constops::ConstantOperators,
    )
    (Dx,Dy,Dxx,Dyy,Lap,Lap2,Lapinv,DxLap,DyLap) = collect(getfield(constops,symbol) for symbol in (:Dx,:Dy,:Dxx,:Dyy,:Lap,:Lap2,:Lapinv,:DxLap,:DyLap))
    (t,s_h,u_h,v_h,z_h,z_x_h,z_y_h,sdot_h,J_h,s,u,v,z,z_x,z_y,sdot,J) = collect(getfield(state,symbol) for symbol in (:t,:s_h,:u_h,:v_h,:z_h,:z_x_h,:z_y_h,:sdot_h,:J_h,:s,:u,:v,:z,:z_x,:z_y,:sdot,:J))
    truncate_hifreq!(s_h, [cfgnum.Kx,cfgnum.Ky], [1,2])
    FFTW.mul!(s, constops.ifftplan, s_h)
    s .= real.(s)
    FFTW.mul!(s_h, constops.fftplan, s)
    
    u_h .= -Dy .* s_h
    v_h .= Dx .* s_h
    z_h .= Lap .* s_h
    z_x_h .= DxLap .* s_h
    z_y_h .= DyLap .* s_h
    for (a_h,a) in ((u_h,u),(v_h,v),(z_h,z),(z_x_h,z_x),(z_y_h,z_y))
        FFTW.mul!(a, constops.ifftplan, a_h)
    end
    # Compute the tendency
    J .= u .* z_x + v .* z_y
    FFTW.mul!(J_h, constops.fftplan, J)
    sdot_h .= Lapinv .* (-J_h*(cfgphys.include_nonlinear) - cfgphys.beta*v_h - cfgphys.r*z_h - cfgphys.nu*(constops.Lap2 .* z_h))
    FFTW.mul!(sdot, constops.ifftplan, sdot_h)
end

function State(t::Float64, s_init_h::Matrix{ComplexF64}, c_init::Matrix{Float64}, cfgnum::ConfigNumerics, cfgphys::ConfigPhysics, constops::ConstantOperators)
    Nx,Ny = size(s_init_h)
    state = State(t, (zeros(ComplexF64, (Nx,Ny)) for _ = 1:16)..., zeros(Float64,(Nx,Ny)))
    state.s_h .= s_init_h
    state.c .= c_init
    complete_state!(state, cfgnum, cfgphys, constops)
    return state
end

struct Intermediates
    state1::State
    state2::State
    state3::State
    state4::State
    f_rand::Matrix{ComplexF64}
    # TODO more stuff related to tracers
end

function Intermediates(t::Float64, cfgnum::ConfigNumerics, cfgphys::ConfigPhysics, constops::ConstantOperators)
    s_init_h = zeros(ComplexF64, (cfgnum.Nx,cfgnum.Ny))
    states = collect(State(t,s_init_h,cfgnum,cfgphys,constops) for _ = 1:4)
    f_rand = zeros(ComplexF64, (cfgnum.Nx, cfgnum.Ny))
    interms = Intermediates(states..., f_rand)
    return interms
end



function copy_state!(state2::State, state1::State)
    for fn in setdiff(fieldnames(State), (:t,))
        getfield(state2, fn) .= getfield(state1, fn)
    end
    state2.t = state1.t
end


function truncate_hifreq!(uh::AbstractArray{ComplexF64}, Kx::Int64, dim::Int64)
    selectdim(uh, dim, (Kx+2):(size(uh,dim)-Kx)) .= 0
end

function truncate_hifreq!(uh::AbstractArray{ComplexF64}, Ks::Vector{Int64}, dims::Vector{Int64})
    for (K,d) in zip(Ks,dims)
        truncate_hifreq!(uh, K, d)
    end
end

function timestep!(
        state_new::State, 
        interms::Intermediates,
        state_old::State, 
        constops::ConstantOperators,
        cfgnum::ConfigNumerics, 
        cfgphys::ConfigPhysics,
        rng::Random.AbstractRNG,
        verbose::Bool = false,
    )
    state1,state2,state3,state4 = collect(getfield(interms,symbol) for symbol in (:state1,:state2,:state3,:state4))
    Kx,Ky,Nx,Ny,dt = collect(getfield(cfgnum,symbol) for symbol in (:Kx,:Ky,:Nx,:Ny,:dt))
    kxgrid,kygrid,kxgrid_phys,kygrid_phys = collect(getfield(constops,symbol) for symbol in (:kxgrid,:kygrid,:kxgrid_phys,:kygrid_phys))
    # Optionally adjust dt 
    # RK4 
    # Stage 1
    copy_state!(state1, state_old)
    # Stage 2
    state2.s_h .= state1.s_h + (dt/2)*state1.sdot_h
    state2.t = state1.t + dt/2
    complete_state!(state2, cfgnum, cfgphys, constops)
    # Stage 3
    state3.s_h .= state1.s_h + (dt/2)*state2.sdot_h
    state3.t = state1.t + dt/2
    complete_state!(state3, cfgnum, cfgphys, constops)
    # Stage 4
    state4.s_h .= state1.s_h + dt*state3.sdot_h
    state4.t = state1.t + dt
    complete_state!(state4, cfgnum, cfgphys, constops)
    # Combining all 
    state_new.s_h .= state_old.s_h + (dt/6) * (state1.sdot_h + 2*(state2.sdot_h + state3.sdot_h) + state4.sdot_h)
    state_new.t = state1.t + dt
    # Add a random component
    interms.f_rand .= 0.0
    for ix = 1:div(Nx,2)
        kx = kxgrid_phys[ix]
        for iy = 1:Ny
            ky = kygrid_phys[iy]
            if abs(sqrt(kx^2 + ky^2) - cfgphys.Kf) <= cfgphys.dKf
                interms.f_rand[ix,iy] = Random.randn(rng, ComplexF64)
                if (ix > 1) && (iy > 1)
                    interms.f_rand[Nx-ix+2,Ny-iy+2] = conj(interms.f_rand[ix,iy])
                else
                    interms.f_rand[ix,iy] = 2*real(interms.f_rand[ix,iy])
                end
            end
        end
    end
    if verbose
        #display(interms.f_rand[1:15,1:15])
        #display(interms.f_rand[Nx-14:Nx,Ny-14:Ny])
        #display(constops.Lapinv[1:15,1:15])
        #display(constops.Lapinv[Nx-14:Nx,Ny-14:Ny])
    end
    interms.f_rand .*= constops.Lapinv .* sqrt(dt * cfgphys.epsilon * cfgphys.Kf / cfgphys.dKf / 2) * Nx * Ny
    if verbose
        #display(interms.f_rand[1:15,1:15])
        #display(interms.f_rand[Nx-14:Nx,Ny-14:Ny])
        @show maximum(abs.(imag.(FFTW.ifft(interms.f_rand))))
        @show maximum(abs.(interms.f_rand))
        @show dt * maximum(abs.(state_new.sdot_h))
    end
    state_new.s_h .+= interms.f_rand
    complete_state!(state_new, cfgnum, cfgphys, constops)
end

function integrate(
        state_init::State,
        interms::Intermediates,
        tinit::Float64,
        tfin::Float64,
        constops::ConstantOperators,
        cfgphys::ConfigPhysics,
        cfgnum::ConfigNumerics,
        rng::Random.AbstractRNG,
    )
    Kx,Ky,Nx,Ny,dt,dt_save,dt_print = collect(getfield(cfgnum,symbol) for symbol in (:Kx,:Ky,:Nx,:Ny,:dt,:dt_save,:dt_print))
    Nt = round(Int, (tfin-tinit)/dt)
    Nt_save = round(Int, (tfin-tinit)/dt_save)
    state_hist = StateHistory(range(tinit+dt_save,tinit+Nt_save*dt_save,Nt_save),zeros(Float64, (Nx,Ny,Nt_save)),zeros(Float64, (Nx,Ny,Nt_save)))
    t = tinit
    state_old = State(t, (zeros(ComplexF64, (Nx,Ny)) for _ = 1:16)...)
    state_interp = State(t, (zeros(ComplexF64, (Nx,Ny)) for _ = 1:16)...)
    state_new = State(t, (zeros(ComplexF64, (Nx,Ny)) for _ = 1:16)...)
    copy_state!(state_old, state_init)
    i_t_save = 0
    i_t_print = 0
    t = tinit
    while t < tfin
        verbose = (div(t,dt_print) > i_t_print)
        timestep!(state_new, interms, state_old, constops, cfgnum, cfgphys, rng, verbose)
        t = state_new.t
        if div(t,dt_save) > i_t_save
            i_t_save += 1
            weight_old = (t - state_hist.t[i_t_save])/dt_save
            weight_new = 1 - weight_old
            state_hist.s[:,:,i_t_save] .= real.(weight_old * state_old.s + weight_new * state_new.s)
            state_hist.f[:,:,i_t_save] .= real.(FFTW.ifft(interms.f_rand))
            #Printf.@printf("t = %.2e, min(s) = %.2e, max(s) = %.2e, \n", t, minimum(real.(state_hist.s[:,:,i_t_save])), maximum(real.(state_hist.s[:,:,i_t_save])), )
        end
        if verbose
            i_t_print += 1
            energy = (1/(2*Nx*Ny))*sum(abs2.(state_new.s_h))
            Printf.@printf("t = %.2e, energy = %.2e, min(s) = %.2e, max(s) = %.2e, \n", t, energy, minimum(real.(state_new.s)), maximum(real.(state_new.s)), )
            #Printf.@printf("max diff = %f\n", maximum(abs2.(state_new.s_h - state_old.s_h)))
        end
        copy_state!(state_old, state_new)
    end
    return state_hist,state_new
end

function save_state_history(state_history::StateHistory, filename::String)
    JLD2.jldopen(filename, "w") do f
        f["t"] = state_history.t
        f["s"] = state_history.s
        f["f"] = state_history.f
    end
end

function save_state(state::State, filename::String)
    JLD2.jldopen(filename, "w") do f
        for fieldname in fieldnames(State)
            f[String(fieldname)] = getfield(state, fieldname)
        end
    end
end

function load_state_history(filename::String)
    f = JLD2.load(filename)
    state_history = StateHistory((f[String(fieldname)] for fieldname in fieldnames(StateHistory))...)
    return state_history
end

function load_state(filename::String)
    f = JLD2.load(filename)
    state = State((f[String(fieldname)] for fieldname in fieldnames(State))...)
    return state
end

function animate_state_history(state_history::StateHistory, cfgnum::ConfigNumerics, cfgphys::ConfigPhysics, constops::ConstantOperators, anim_filename::String, field2heatmap::Symbol, field2contour::Symbol, tspan::Vector{Float64})
    fig = Figure()
    lout = fig[1:2,1:1] = GridLayout()
    ax_s = Axis(lout[1,1], xlabel="x", ylabel="y", title=Printf.@sprintf("%s (color), %s (contours)", String(field2heatmap), String(field2contour)))
    ax_cb = Axis(lout[2,1])
    rowsize!(lout, 1, Relative(5/6))
    hidedecorations!(ax_cb)
    framerate = 12
    tidx_init = findfirst(state_history.t .>= tspan[1])
    tidx_fin = findlast(state_history.t .<= tspan[2])
    tidx = round.(Int, range(tidx_init,tidx_fin,length=min(tidx_fin-tidx_init+1,200)))
    Nt = length(tidx)
    xmin,ymin,Lx,Ly = collect(getfield(cfgphys,symbol) for symbol in (:xmin,:ymin,:Lx,:Ly))
    Kx,Ky,Nx,Ny,dt,dt_save = collect(getfield(cfgnum,symbol) for symbol in (:Kx,:Ky,:Nx,:Ny,:dt,:dt_save))
    xgrid,ygrid,kxgrid,kygrid = collect(getfield(constops,symbol) for symbol in (:xgrid,:ygrid,:kxgrid,:kygrid))
    s_init_h = FFTW.fft(state_history.s[:,:,tidx[1]])
    state = State(state_history.t[tidx[1]], s_init_h, cfgnum, cfgphys, constops)
    field_heat = zeros(Float64, (Nx,Ny,Nt))
    field_cont = zeros(Float64, (Nx,Ny,Nt))
    for (i_snap,i_t) in enumerate(tidx)
        state.s_h .= FFTW.fft(state_history.s[:,:,i_t])
        complete_state!(state, cfgnum, cfgphys, constops)
        field_heat[:,:,i_snap] .= real.(getfield(state, field2heatmap))
        field_cont[:,:,i_snap] .= real.(getfield(state, field2contour))
    end
    crglob_heat = (-maximum(abs.(field_heat)), maximum(abs.(field_heat)))
    crglob_cont = (-maximum(abs.(field_cont)), maximum(abs.(field_cont)))
    record(fig, anim_filename) do io
        for (i_snap,i_t) in enumerate(tidx)
            objs = []
            fh = field_heat[:,:,i_snap]
            fc = field_cont[:,:,i_snap]
            crloc_heat = (-maximum(abs.(fh)),maximum(abs.(fh)))
            crloc_cont = (-maximum(abs.(fc)),maximum(abs.(fc)))
            cr_heat = crglob_heat
            cr_cont = crglob_cont
            levels_pos = range(0,cr_cont[2],length=6)[2:end]
            levels_neg = range(cr_cont[1],0,length=6)[1:end-1]
            #println("i_snap = ", i_snap, ", min(s) = ", minimum(s), ", max(s) = ", maximum(s))
            img = image!(ax_s, (xmin,xmin+Lx), (ymin,ymin+Ly), fh, colormap=:vik, colorrange=cr_heat,)
            push!(objs, (ax_s,img))
            cbar = Colorbar(lout[2,1], img, vertical=false)
            push!(objs, (cbar,))
            copos = contour!(ax_s, (xmin,xmin+Lx), (ymin,ymin+Ly), fc, levels=levels_pos, color=:black)
            push!(objs, (ax_s,copos))
            coneg = contour!(ax_s, (xmin,xmin+Lx), (ymin,ymin+Ly), fc, levels=levels_neg, color=:black, linestyle=:dash)
            push!(objs, (ax_s,coneg))
            ax_s.title = Printf.@sprintf("t = %.2f", state_history.t[i_t])
            recordframe!(io)
            for obj in objs
                delete!(obj...)
            end
        end
    end
end

function initialize_random_vorticity(cfgphys::ConfigPhysics, cfgnum::ConfigNumerics, constops::ConstantOperators, rng::Random.AbstractRNG)
    xmin,ymin,Lx,Ly = (getfield(cfgphys,symb) for symb in (:xmin,:ymin,:Lx,:Ly))
    Nx,Ny = (getfield(cfgnum,symb) for symb in (:Nx,:Ny))
    xgrid,ygrid = (getfield(constops,symb) for symb in (:xgrid,:ygrid))
    num_vortices = 10
    velocity_scale = 0.00001 
    vortex_xscale = Lx/300
    vortex_yscale = Ly/300
    z_init = zeros(ComplexF64, (Nx,Ny))
    for i_vortex = 1:num_vortices
        x = xmin + Lx*Random.rand(rng, Float64)
        y = ymin + Ly*Random.rand(rng, Float64)
        sgn = Random.rand(rng, [-1,1])
        xdist = min.(abs.(xgrid .- x), abs.(Lx .- (xgrid .- x)))
        ydist = min.(abs.(ygrid .- y), abs.(Ly .- (ygrid .- y)))
        z_init .+= (1/(2*pi*(vortex_xscale^2+vortex_yscale^2)))*exp.(-broadcast(+, (xdist./vortex_xscale).^2, (ydist'./vortex_yscale).^2))
    end
    z_init .*= pi*sqrt(Lx^2+Ly^2)*velocity_scale
    return z_init
end



function one_mode_integration()
    todo = Dict(
                "integrate" =>                 0,
                "animate" =>                   1,
               )
    tinit,tfin = 0.0,10.0
    base_dir = "/Users/justinfinkel/Documents/postdoc_mit/computing/tracer_extremes_results/2026-07-27"
    cfgphys = ConfigPhysics(epsilon=0.0,beta=0.0)
    cfgnum = ConfigNumerics()
    abbrv_phys = "OneMode" * abbreviate_config_numbers(cfgphys)
    savedir = joinpath(base_dir, abbrv_phys)
    mkpath(savedir)
    constops = ConstantOperators(cfgphys,cfgnum)
    # Initialize a single mode 
    kx = 1
    ky = 2
    amplitude = 0.2
    phase = pi/3
    s_init_h = 
    s_init,s_init_h = analytic_solution_onemode(tinit, kx, ky, amplitude, phase, cfgphys, cfgnum, constops)
    #s_init_h = FFTW.fft(s_init, [1,2])
    println("s_init_h[1:4,1:4] = ")
    display(s_init_h[1:4,1:4])
    println("how many nonzeros? ", sum(s_init_h .!= 0)) 
    println("how many above 1e-10? ", sum(abs2.(s_init_h) .>= 1e-20)) 

    state_init = State(tinit, s_init_h, cfgnum, cfgphys, constops)
    interms = Intermediates(tinit, cfgnum, cfgphys, constops)

    state_history_filename = joinpath(savedir,"state_history.jld2")
    warmend_filename = joinpath(savedir,"warmend.jld2")
    if todo["integrate"] == 1
        state_history,state_fin = integrate(state_init, interms, tinit, tfin, constops, cfgphys, cfgnum, rng)
        save_state_history(state_history, state_history_filename)
        save_state(state_fin,warmend_filename)
    else
        state_history = load_state_history(state_history_filename)
        state_fin = load_state(warmend_filename)
    end

    # Construct analytic solution
    Nx,Ny,Nt_history = size(state_history.s)
    state_history_analytic = StateHistory(zeros(Nt_history), zeros(Float64, (Nx,Ny,Nt_history)))
    state_history_analytic.t .= state_history.t
    for (i_t,t) in enumerate(state_history_analytic.t)
        s,s_h = analytic_solution_onemode(t,kx,ky,amplitude,phase,cfgphys,cfgnum,constops)
        state_history_analytic.s[:,:,i_t] .= s
        Printf.@printf("At time %.2f, (min,max) s = (%.2f,%.2f)\n", t, minimum(state_history_analytic.s[:,:,i_t]), maximum(state_history_analytic.s[:,:,i_t]))
    end

    anim_filename_numerical = joinpath(savedir,"anim_numerical.mp4")
    anim_filename_analytic = joinpath(savedir,"anim_analytic.mp4")
    if todo["animate"] == 1
        animate_state_history(state_history, cfgnum, cfgphys, constops, anim_filename_numerical)
        animate_state_history(state_history_analytic, cfgnum, cfgphys, constops, anim_filename_analytic)
    end

end

function analytic_solution_onemode(t::Float64,kx::Int64,ky::Int64,amplitude::Float64,phase::Float64,cfgphys::ConfigPhysics,cfgnum::ConfigNumerics,constops::ConstantOperators)
    kx_phys = kx*2*pi/cfgphys.Lx
    ky_phys = ky*2*pi/cfgphys.Ly
    damping_rate = cfgphys.r + cfgphys.nu * (kx_phys^2 + ky_phys^2)^2
    s_h = zeros(ComplexF64, (cfgnum.Nx,cfgnum.Ny))
    s_h[kx+1,ky+1] = (amplitude/2) * exp(-damping_rate*t + 1im*(phase + t*(kx_phys*cfgphys.beta/(kx_phys^2 + ky_phys^2)))) * cfgnum.Nx * cfgnum.Ny 
    s_h[cfgnum.Nx-kx+1,cfgnum.Ny-ky+1] = conj(s_h[kx+1,ky+1])
    s = real.(FFTW.ifft(s_h, [1,2]))
    return (s,s_h)
end
    
function freely_decaying_integration()
    todo = Dict(
                "integrate" =>                 1,
                "animate" =>                   1,
               )
    tinit,tfin = 0.0,100.0
    base_dir = "/net/bstor002.ib/pog/001/ju26596/jesus_project/barotropic/2024-08-11/0"
    cfgphys = ConfigPhysics(epsilon=0.0)
    cfgnum = ConfigNumerics()
    constops = ConstantOperators(cfgphys,cfgnum)

    abbrv_phys = "Decaying" * abbreviate_config_numbers(cfgphys)
    savedir = joinpath(base_dir, abbrv_phys)
    mkpath(savedir)

    xmin,ymin,Lx,Ly = collect(getfield(cfgphys,symbol) for symbol in (:xmin,:ymin,:Lx,:Ly))
    Kx,Ky,Nx,Ny,dt,dt_save = collect(getfield(cfgnum,symbol) for symbol in (:Kx,:Ky,:Nx,:Ny,:dt,:dt_save))
    xgrid,ygrid,kxgrid,kygrid = collect(getfield(constops,symbol) for symbol in (:xgrid,:ygrid,:kxgrid,:kygrid))
    rng = Random.MersenneTwister(203981)
    # Seed little vortices
    z_init = initialize_random_vorticity(cfgphys, cfgnum, constops, rng)
    z_init_h = FFTW.fft(z_init)
    s_init_h = constops.Lapinv .* z_init_h

    state_init = State(tinit, s_init_h, cfgnum, cfgphys, constops)
    interms = Intermediates(tinit, cfgnum, cfgphys, constops)

    state_history_filename = joinpath(savedir,"state_history.jld2")
    warmend_filename = joinpath(savedir,"warmend.jld2")
    if todo["integrate"] == 1
        state_history,state_fin = integrate(state_init, interms, tinit, tfin, constops, cfgphys, cfgnum)
        save_state_history(state_history, state_history_filename)
        save_state(state_fin,warmend_filename)
    else
        state_history = load_state_history(state_history_filename)
        state_fin = load_state(warmend_filename)
    end

    anim_filename = joinpath(savedir,"anim.mp4")
    if todo["animate"] == 1
        animate_state_history(state_history, cfgnum, cfgphys, constops, anim_filename)
    end

end

function stochastic_forcing_integration()
    todo = Dict(
                "integrate" =>                 1,
                "animate" =>                   1,
               )
    tinit,tfin = 0.0,2.0
    base_dir = "/Users/justinfinkel/Documents/postdoc_mit/computing/tracer_extremes_results/2026-07-27"
    cfgphys = ConfigPhysics(beta=10.0,epsilon=1/4*8.4e-6)
    cfgnum = ConfigNumerics()
    constops = ConstantOperators(cfgphys,cfgnum)

    abbrv_phys = "Forced" * abbreviate_config_numbers(cfgphys)
    savedir = joinpath(base_dir, abbrv_phys)
    mkpath(savedir)

    xmin,ymin,Lx,Ly = collect(getfield(cfgphys,symbol) for symbol in (:xmin,:ymin,:Lx,:Ly))
    Kx,Ky,Nx,Ny,dt,dt_save = collect(getfield(cfgnum,symbol) for symbol in (:Kx,:Ky,:Nx,:Ny,:dt,:dt_save))
    xgrid,ygrid,kxgrid,kygrid = collect(getfield(constops,symbol) for symbol in (:xgrid,:ygrid,:kxgrid,:kygrid))
    z_init = zeros(ComplexF64, (Nx,Ny))
    rng = Random.MersenneTwister(203981)
    # Seed little vortices
    z_init = initialize_random_vorticity(cfgphys, cfgnum, constops, rng)
    z_init_h = FFTW.fft(z_init)
    s_init_h = constops.Lapinv .* z_init_h

    state_init = State(tinit, s_init_h, cfgnum, cfgphys, constops)
    interms = Intermediates(tinit, cfgnum, cfgphys, constops)

    state_history_filename = joinpath(savedir,"state_history.jld2")
    warmend_filename = joinpath(savedir,"warmend.jld2")
    if todo["integrate"] == 1
        state_history,state_fin = integrate(state_init, interms, tinit, tfin, constops, cfgphys, cfgnum, rng)
        save_state_history(state_history, state_history_filename)
        save_state(state_fin,warmend_filename)
    else
        state_history = load_state_history(state_history_filename)
        state_fin = load_state(warmend_filename)
    end

    if todo["animate"] == 1
        field2contour = :s
        for field2heatmap in (:z,:u)
            anim_filename = joinpath(savedir,Printf.@sprintf("anim_%s.mp4",String(field2heatmap)))
            animate_state_history(state_history, cfgnum, cfgphys, constops, anim_filename, field2heatmap, field2contour, [tfin-100,tfin])
        end
    end

end
stochastic_forcing_integration()



        



    


    

