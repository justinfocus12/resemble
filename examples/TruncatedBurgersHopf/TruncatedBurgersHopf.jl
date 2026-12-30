using Printf: @sprintf
using UnPack: @unpack
using Statistics: quantile, median, mean
import Random
using JLD2: jldopen, jldsave
using CairoMakie
import FFTW
import SparseArrays
import LinearAlgebra 
import TOML


Base.@kwdef struct TBHParams{NFr<:Real}
    Kx::Int64 = 8 # truncation wavenumber 
    consmom::NTuple{3,Bool} = (true,true,false)
    dtstep::Rational{Int64} = 1//60
end

function slug(tbhpm::TBHParams{NFr}) where NFr<:Real
    return @sprintf("TBH_K%d_dt%do%d", tbhpm.Kx, tbhpm.dtstep.num, tbhpm.dtstep.den)
end
function label(tbhpm::TBHParams{NFr}) where NFr<:Real
    return "TBH"
end

Base.@kwdef struct TBHSimRK4{NFr<:Real} 
    # Convenience 
    Kx::Int64 

    # State vector
    t::Ref{NFr}
    uokpad::Vector{Complex{NFr}}
    umom::Vector{NFr} # either keep fixed or update each step, depending on what we want to conserve
    # Scratch for nonlinear tendencies (and this can be both quadratic and cubic) 
    uox::Vector{NFr} # u on spatial grid
    u2ox::Vector{NFr} # u^2 on spatial grid
    u2okpad::Vector{Complex{NFr}} # u^2 on spectral grid 
    u3ofx::Vector{NFr} # u^3 on spatial grid
    u3okpad::Vector{Complex{NFr}} # u^3 on spectral grid

    A::Vector{Complex{NFr}} # nonlinear tendency coefficients 

    # Scratch 
    uokpada::Vector{Complex{NFr}}
    uokpadb::Vector{Complex{NFr}}
    uokpadc::Vector{Complex{NFr}}
    uoxa::Vector{NFr}
    uoxb::Vector{NFr}
    uoxc::Vector{NFr}
    # Nonlinear tendencies at each stage
    G0::Vector{Complex{NFr}}   # F(u_n)
    Ga::Vector{Complex{NFr}}   # F(a_n)
    Gb::Vector{Complex{NFr}}   # F(b_n)
    Gc::Vector{Complex{NFr}}   # F(c_n)

    # For explicit moment conservation
    Gp::Vector{Complex{NFr}}   # projected final energy update

    function TBHSimRK4(tbhpm::TBHParams{NFr}) where {NFr<:Real}
        Kx = tbhpm.Kx
        Nx     = 2^ceil(Int64, log2(4*Kx))
        Kxpad  = div(Nx, 2)
        ks = NFr.(0:Kx)

        uokpad,uokpada,uokpadb,uokpadc,u2okpad,u3okpad = ntuple(_->zeros(Complex{NFr}, Kxpad+1), 6)
        G0,Ga,Gb,Gc,Gp = ntuple(_->zeros(Complex{NFr}, Kx+1), 5)
        uox,u2ox,u3ox,uoxa,uoxb,uoxc = ntuple(_->zeros(NFr, Nx), 6)
        umom = NFr[0,0,0]
        t = Ref{NFr}(0)

        A = (-1im*pi) .* ks

        return new{NFr}(
                        Kx,
                        t, uokpad, umom,
                        uox, u2ox, u2okpad, u3ox, u3okpad, 
                        A,
                        uokpada, uokpadb, uokpadc, uoxa, uoxb, uoxc,
                        G0, Ga, Gb, Gc, Gp,
                       ) 
    end
end

function initialize_state!(
        sim::TBHSimRK4{NFr}, uok::Vector{Complex{NFr}},umom::Union{Nothing,Vector{NFr}}, t::NFr 
    ) where NFr<:Real
    # First build without the mean 
    for i = 1:sim.Kx+1
        sim.uokpad[i] = uok[i]
    end
    if isnothing(umom)
        umom = NFr[uok[1], meansquaredev(uok), meancubedev(uok)]
    end
    sim.umom .= umom
    sim.t[] = t
end

function timestep!(sim::TBHSimRK4{NFr}, tbhpm::TBHParams{NFr}) where NFr<:Real
    @unpack (
             Kx,
             t, uokpad, umom,
             uox, u2ox, u2okpad, 
             A,
             uokpada, uokpadb, uokpadc, 
             uoxa, uoxb, uoxc,
             G0, Ga, Gb, Gc, Gp,
            ) = sim 
    @unpack (
             consmom,
            ) = tbhpm
    Nx = length(uox)
    NLTfun!(GG,UUpad) = nonlinear_tendency!(GG, u2okpad, u2ox, uox, UUpad, t[], A, Kx)

    h = tbhpm.dtstep

    NLTfun!(G0,uokpad)
    uokpada[1:(Kx+1)] .= uokpad[1:(Kx+1)] .+ (h/2).*G0
    NLTfun!(Ga,uokpada)
    uokpadb[1:(Kx+1)] .= uokpad[1:(Kx+1)] .+ (h/2).*Ga
    NLTfun!(Gb,uokpadb)
    uokpadc[1:(Kx+1)] .= uokpad[1:(Kx+1)] .+ h.*Gb
    NLTfun!(Gc,uokpadc)

    # Nonlinear update 
    Gp .= (h/6).*(G0 .+ (Ga.+Gb).*2 .+ Gc) .+ uokpad[1:(Kx+1)] 

    if consmom[1] || consmom[2]
        # Remove the mean after first saving to restore after corection 
        Gp1 = real(Gp[1])
        Gp[1] = 0
        uokpada[1:(Kx+1)] .= Gp
        uokpada[(Kx+2):end] .= 0
        if consmom[2]
            uokpada .*= umom[2] /  meansquaredev(uokpada)
            #uokpada .*= sqrt(umom[2]  / meansquaredev(uokpada))
        end
        Gp .= uokpada[1:(Kx+1)]
        # Restore the mean 
        Gp[1] = (consmom[1] ? uokpad[1] : Gp1)
    end

    uokpad[1:(Kx+1)] .= Gp
    uokpad[(tbhpm.Kx+2):end] .= 0
    # tabulate conserved quantities
    if !consmom[1]
        umom[1] = uokpad[1]
    end
    uokpad[1] = 0 # only temporarily
    if !consmom[2]
        umom[2] = meansquaredev(uokpad)
    end
    uox .= FFTW.irfft(uokpad, Nx).*Nx
    if !consmom[3]
        umom[3] = mean(uox.^3)
    end
    uokpad[1] = umom[1]
    uox .+= real(uokpad[1])

    t[] += h
end


function compute_square!(u2ok::Vector{Complex{NFr}}, u2ox::Vector{NFr}, uox::Vector{NFr}, uok::Vector{Complex{NFr}}) where NFr<:Real
    # By our convention, 
    Nx = length(u2ox)
    uox .= FFTW.irfft(uok, Nx) .* Nx 
    u2ox .= uox.^2 # could add spatial perturbations here 
    u2ok .= FFTW.rfft(u2ox) ./ Nx
end

function nonlinear_tendency!(
        dtuok_nonlinear::Vector{Complex{NFr}}, 
        u2okpad::Vector{Complex{NFr}}, 
        u2ox::Vector{NFr}, 
        uox::Vector{NFr}, 
        uokpad::Vector{Complex{NFr}}, 
        t::NFr, 
        A2::Vector{Complex{NFr}}, 
        Kx::Int64
    ) where NFr<:Real
    Kx = length(dtuok_nonlinear) - 1
    compute_square!(u2okpad, u2ox, uox, uokpad)
    dtuok_nonlinear .= A2.*u2okpad[1:(Kx+1)]
    dtuok_nonlinear[(Kx+2):end] .= 0
end

function getuok(sim::TBHSimRK4)
    return sim.uokpad[1:(sim.Kx+1)]
end

function regionbounds_standard()
    regionbounds = 2pi.*(1/2 .+ (-1,1)./16)
    return regionbounds
end

function qoisfun_standard(uok::Vector{Complex{NFr}}) where NFr<:Real
    regionbounds = NFr.(regionbounds_standard())
    qois = zeros(NFr, 6)
    qois[1] = spec2gridpoint(uok,NFr(pi))
    qois[2] = regional_integral(spec2grid(uok,2*(length(uok)-1)), regionbounds...)./(regionbounds[2]-regionbounds[1])
    qois[3] = uok[1]
    qois[4] = spec2gridpoint(uok,NFr(pi))^2/2
    qois[5] = regional_integral(spec2grid(uok,2*(length(uok)-1)).^2 ./ 2, regionbounds...)./(regionbounds[2]-regionbounds[1])
    qois[6] = meansquare(uok)/2
    return qois
end
function qoinames_standard()
    # abbreviations (pt,rm,gm) stands for (point, regional mean, global mean) 
    return (:upt, :urm, :ugm, :Ept, :Erm, :Egm)
end

function qoifuns_standard(NFr::Type{<:Real})
    regionbounds = NFr.(regionbounds_standard())
    qoifuns = (;
               upt = uok->spec2gridpoint(uok,NFr(pi)),
               urm = uok->regional_integral(spec2grid(uok,2*(length(uok)-1)), regionbounds...)./(regionbounds[2]-regionbounds[1]),
               ugm = uok->uok[1],
               Ept = uok->spec2gridpoint(uok,NFr(pi))^2/2,
               Erm = uok->regional_integral(spec2grid(uok,2*(length(uok)-1)).^2 ./ 2, regionbounds...)./(regionbounds[2]-regionbounds[1]),
               Egm = uok->meansquare(uok)/2,
              )
    return qoifuns
end

function qoislabel_standard(qoiname::Symbol; label_field::Bool=true, label_region::Bool=true)
    field_label = label_field ? (
                                 startswith(String(qoiname), "u") ? "𝑢" : "(½)𝑢²" 
                                ) : ""
    region_label = ""
    if label_region
        if qoiname in [:upt,:Ept]
            region_label = "(𝑥=π)"
        elseif qoiname in [:urm, :Erm]
            region_label = @sprintf("mean(𝑥∈2π⋅[%.2f,%.2f])", (regionbounds_standard()./(2pi))...)
        elseif qoiname in [:ugm,:Egm]
            region_label = "mean(𝑥∈2π⋅[0,1])"
        end
    end
    return @sprintf("%s%s", field_label, region_label) 
end

function trajectorize(F::Function)
    # F: vector -> scalar
    G = V->mapslices(F, V; dims=1)[1,:]
    return G
end

function trajectorize(F::typeof(spec2gridpoint))
    function G(uoksnaps::Matrix{NFr},x::NFr) where NFr<:Real
        Kx = size(uoksnaps,1) - 1
        cc = cos.((0:Kx).*x)
        ss = sin.((0:Kx).*x)
        uatx .= (cc'*real.(uoksnaps) .- ss'*imag.(uoksnaps))'
        return uatx
    end
    return G
end

function meansquare(uok::Vector{Complex{NFr}}) where NFr<:Real
    return abs2(uok[1]) + meansquaredev(uok)
end

function meansquaredev(uok::Vector{Complex{NFr}}) where NFr<:Real
    msd = Float64(0)
    for i = 2:length(uok)
        msd += abs2(uok[i])
    end
    return NFr(2*msd)
end
function meancubedev(uok::Vector{Complex{NFr}}) where NFr<:Real
    Nx = 2*length(uok) - 2
    u3 = mean((FFTW.irfft(uok, Nx).*Nx .- real(uok[1])).^3)
    return u3
end

function integrate_and_observe!(
        uoksnaps::Matrix{Complex{NFr}}, 
        umomsnaps::Matrix{NFr},
        uok_term::Vector{Complex{NFr}},
        umom_term::Vector{NFr},
        uok_init::Vector{Complex{NFr}}, 
        umom_init::Vector{NFr},
        t_init::NFr, 
        Nstep_persnap::Int64, 
        step_first_snap::Int64, # how many timesteps until the first snapshot is recorded 
        tbhpm::TBHParams{NFr}, 
        # Quantity of interest functions 
        qoisfun,
        # Perturbation functions 
        pertfun_generic,
        pert_generic, 
        ;
        verbose=false
    ) where NFr<:Real
    sim = TBHSimRK4(tbhpm) #create_sim(tbhpm)
    initialize_state!(sim, uok_init, umom_init, t_init)
    Nsnap = size(uoksnaps, 2)
    qoisnaps = zeros(NFr, (length(qoisfun(getuok(sim))), Nsnap))
    Nstep = step_first_snap + Nstep_persnap*(Nsnap-1)
    i_snap = 1
    if step_first_snap == 0
        uoksnaps[:,i_snap] .= sim.uokpad[1:tbhpm.Kx+1]
        umomsnaps[:,i_snap] .= sim.umom
        qoisnaps[:,i_snap] .= qoisfun(getuok(sim))
        i_snap += 1
    end
    t_first_snap = t_init + step_first_snap*tbhpm.dtstep
    for i_step = 1:Nstep
        pertfun_generic(sim,pert_generic)
        timestep!(sim, tbhpm)
        if mod(i_step-step_first_snap, Nstep_persnap) == 0
            sim.t[] = t_init + (step_first_snap+i_step)*tbhpm.dtstep # reduce accumulated error
            uoksnaps[:,i_snap] .= sim.uokpad[1:tbhpm.Kx+1]
            umomsnaps[:,i_snap] .= sim.umom
            qoisnaps[:,i_snap] .= qoisfun(getuok(sim))
            i_snap += 1
        end
    end
    uok_term .= sim.uokpad[1:tbhpm.Kx+1]
    umom_term .= sim.umom
    if verbose
        @show meansquare(sim.uokpad), meancubedev(sim.uokpad)
    end
    #
    return qoisnaps,sim
end
    

function integrate(uok_init::Vector{Complex{NFr}}, umom_init::Union{Nothing,Vector{NFr}}, t_init::NFr, Nstep::Int64, Nstep_persnap::Int64, step_first_snap::Int64, tbhpm::TBHParams{NFr}) where NFr<:Real
    
    # Initialize the simulation
    sim = TBHSimRK4(tbhpm)
    initialize_state!(sim, uok_init, umom_init, t_init;  )

    Nsnap = div(Nstep-step_first_snap, Nstep_persnap) + 1

    uoksnaps = zeros(Complex{NFr},(tbhpm.Kx+1, Nsnap))
    umomsnaps = zeros(NFr, (3,Nsnap))
    i_snap = 1
    if step_first_snap == 0
        uoksnaps[:,i_snap] .= sim.uokpad[1:tbhpm.Kx+1]
        umomsnaps[:,i_snap] .= sim.umom
        i_snap += 1
    end
    for i_step = 1:Nstep
        timestep!(sim, tbhpm)
        if mod(i_step-step_first_snap, Nstep_persnap) == 0
            uoksnaps[1:tbhpm.Kx+1,i_snap] .= sim.uokpad[1:tbhpm.Kx+1]
            umomsnaps[:,i_snap] .= sim.umom
            i_snap += 1
        end
    end
    return uoksnaps,umomsnaps,sim
end

function spec2gridpoint(uok::Vector{Complex{NFr}}, x::NFr) where {NFr<:Real}
    uox = real(uok[1]) 
    Kx = length(uok)-1
    for k = 1:Kx
        uox += 2*(real(uok[k+1]) * cos(k*x) - imag(uok[k+1]) * sin(k*x))
    end
    return uox
end

function spec2grid(uok::Vector{Complex{NFr}}, Nx::Integer) where NFr<:Real
    Kx = div(Nx,2)
    uokpad = zeros(Complex{NFr},Kx+1)
    Kxpad = min(Kx, length(uok)-1)
    uokpad[1:Kxpad+1] .= uok[1:Kxpad+1]
    uox = FFTW.irfft(uokpad,Nx) .* Nx
    return uox
end

function spec2grid(uoksnaps::Matrix{Complex{NFr}}, Nx::Integer) where NFr<:Real
    Nt = size(uoksnaps,2)
    Kx = div(Nx,2)
    uokpadsnaps = zeros(Complex{NFr}, (Kx+1,Nt))
    Kxpad = min(Kx, size(uoksnaps,1)-1)
    uokpadsnaps[1:Kxpad+1,:] .= uoksnaps[1:Kxpad+1,:]
    uoxsnaps = FFTW.irfft(uokpadsnaps, Nx, 1) .* Nx
    return uoxsnaps
end

function regional_integral(u::Vector{NFr}, xlo::NFr, xhi::NFr) where NFr<:Real
    # TODO 
    @assert 0 <= xlo < xhi <= 2pi
    A = NFr(0)
    Nx = length(u)
    dx = NFr(2pi/(Nx-1))
    ixlo,ixhi = (x->clamp(round(Int64, x/(2pi)*(Nx-1)), 0, Nx-1) + 1).((xlo,xhi))
    A = dx.*(u[ixlo] + u[ixhi] + sum(u[(ixlo+1):(ixhi-1)]).*2)
    return A
end

function regional_integral(u::Vector{Complex{NFr}}, xlo::NFr, xhi::NFr) where NFr<:Real
    # TODO 
    @assert 0 <= xlo < xhi <= 2pi
    Kx = length(u) - 1
    A = real(u[1]) * (xhi - xlo)
    for k = 1:Kx
        A += NFr(2/k) * (real(u[1+k]) * (sin(k*xhi) - sin(k*xlo)) + imag(u[1+k]) * (cos(k*xhi) - cos(k*xlo)))
    end
    return A
end

function test_regional_integral()
    # TODO 
    rng = Random.MersenneTwister(8472)
    Kx = 5
    Nx = 2^12 + 1
    NFr = Float32
    u = Random.rand(rng, NFr, 2*Kx+1)
    xs = collect(range(0, 2pi; length=Nx))
    ugrid = spec2grid(u, Nx)
    xlo,xhi = NFr(2pi) .* NFr.([0, 1/2].+.1) #sort(Random.rand(rng, NFr, 2))
    ixlo,ixhi = floor.(Int64, [xlo,xhi].*(Nx/(2pi)))
    A_grid = mean(ugrid[ixlo:ixhi]) * (xhi - xlo)
    A_spec = regional_integral(u, xlo, xhi)
    println(@sprintf("A_grid = %.2f, A_spec = %.2f", A_grid, A_spec))
end




#
# ------------- end Observables -----------------------------
# -------------- begin plotting ---------------
function plot_hov_trace(
        history_filepaths::Vector{String}, 
        figure_filepath::String, tmin::Real, tmax::Real; kwargs...)
    read_history_filepath(history_filepath) = jldopen(history_filepath, "r") do f
        return f["uoksnaps"],f["tsnaps"]
    end
    concat_two_histories(h1,h2) = (hcat(h1[1],h2[1]), vcat(h1[2][:,2:end], h2[2][2:end]))
    uoksnaps,tsnaps = reduce(concat_two_histories, map(read_history_filepath,history_filepaths))
    itmin = 1 #max(1,searchsortedlast(tsnaps,tmin))
    itmax = size(uoksnaps,2) #max(1,searchsortedlast(tsnaps,tmax))
    plot_hov_trace(uoksnaps[:,itmin:itmax],tsnaps[itmin:itmax],figure_filepath; kwargs...)
end

function plot_hovmoller(history_filepath::String, figure_filepath::String; kwargs...)
    uoksnaps,tsnaps = jldopen(history_filepath, "r") do f
        return f["uoksnaps"],f["tsnaps"]
    end
    plot_hovmoller(uoksnaps,tsnaps,figure_filepath; kwargs...)
end
function theme_legend()
    thmleg = (;
              titlesize=12, labelsize=10,
              labelfont="Menlo", titlefont="Menlo",
              framevisible=false,
             )
    return thmleg
end

function theme_cbar()
    thmcb = (;
             labelsize=10, ticklabelsize=8, labelfont="Menlo", ticklabelfont="Menlo",
            )
    return thmcb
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
function plot_hov_trace(uoksnaps::Matrix{Complex{NFr}}, tsnaps::Vector{Rational{Int64}}, outfilepath::String; tbhpmlabel="", x_targets_perpi=[1//1]) where NFr<:Real
    _,Nt = size(uoksnaps)
    Nx = 257
    ugsnaps = spec2grid(uoksnaps, Nx)
    uglimits = [-1,1].*maximum(abs.(ugsnaps))
    xs = collect(range(0, 2pi; length=Nx))
    x_targets_perpi = sort(x_targets_perpi, rev=true)
    Nxtgt = length(x_targets_perpi)

    # Local observable: u measured at a specific x (uatx)
    xidx = [argmin(abs.(xs .- x_target_perpi*pi)) for x_target_perpi=x_targets_perpi] # location where the observable is measured 
    uatxs = ugsnaps[xidx,:]
    thmax = theme_ax()
    xlimits = (0, 2pi)
    dt = tsnaps[2]-tsnaps[1]
    tlimits = (tsnaps[1]-dt/2, tsnaps[end]+dt/2)

    fig = Figure(size=(500,150+75*Nxtgt))
    lout = fig[1,1] = GridLayout()

    axhov = Axis(lout[1,1]; thmax..., xticklabelsvisible=false, ylabel="𝑥", yticks=([0,pi,2pi], ["0","π", "2π"]), limits=((tsnaps[1]-dt/2,tsnaps[end]+dt/2),xlimits), title=tbhpmlabel*" 𝑢(𝑥,𝑡)")
    heatmap!(axhov, tsnaps, xs, ugsnaps'; colormap=:coolwarm, colorrange=uglimits)
    hlines!(axhov, xs[xidx]; color=:black, linestyle=(:dash,:dense))

    utickvalues = [uglimits[1]*2/3, 0, uglimits[2]*2/3]
    uticklabels = map(uval->@sprintf("%.1f", uval), utickvalues)
    get_uatx_label(x_target_perpi) = (1==x_target_perpi ? "π" : @sprintf("%.1fπ", x_target_perpi))
    axs_uatx = [Axis(lout[1+iix,1]; thmax..., ylabel=@sprintf("𝑢(%s,𝑡)", get_uatx_label(x_targets_perpi[iix])), ylabelrotation=pi/2, xlabel="Time", limits=(tlimits, tuple(uglimits...)), yticks=(utickvalues, uticklabels), xlabelvisible=(iix==Nxtgt), xticklabelsvisible=(iix==Nxtgt)) for (iix,ix) in enumerate(xidx)]
    for (iix,ix) in enumerate(xidx)
        lines!(axs_uatx[iix], tsnaps, uatxs[iix,:]; color=:black)
    end

    linkxaxes!(axhov, axs_uatx...)
    rowsize!(lout, 1, Relative(2/4))
    rowgap!(lout, 1, 10)
    for row = 2:Nxtgt
        rowgap!(lout, row, 1)
    end
    save(outfilepath, fig)
end
#
# -------------- end plotting ------------------------------
#
function main()
    NFr = Float32
    tbhpm = TBHParams{NFr}()
    uok_init = zeros(Complex{NFr}, tbhpm.Kx+1)
    rng = Random.MersenneTwister(48301)
    Random.rand!(rng, @view(uok_init[2:3]))
    uok_init .*= 0.05
    umom_init = NFr[0, meansquaredev(uok_init), meancubedev(uok_init)]
    t_init = NFr(0)
    Nstep = Int64(900//tbhpm.dtstep)
    dtsnap = 1//30
    Nstep_persnap = Int64(dtsnap//tbhpm.dtstep)
    step_first_snap = 0
    uoksnaps,umomsnaps,sim = integrate(uok_init, umom_init, t_init, Nstep, Nstep_persnap, step_first_snap, tbhpm)
    Nsnapplot = min(size(uoksnaps,2), Int64(300//dtsnap))
    plot_hov_trace(uoksnaps[:,end-Nsnapplot:end],collect(0:Nsnapplot).*dtsnap,"hovsamp.png")
    return uoksnaps,umomsnaps,sim
end
#=
=#
