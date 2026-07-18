include("../../src/ModAlgEns.jl")
include("../../src/displayfuns.jl")
include("./TruncatedBurgersHopf.jl")

using Enzyme: autodiff, Forward, ForwardWithPrimal, Const, Duplicated
import ForwardDiff

Base.@kwdef struct TBHDFParams{TT<:Integer,NFr<:Real} <: AbstractAlgoParams
    init_time::TT = 0
    duration_spinup::TT
    duration_trunk::TT
    duration_branch::TT
    num_branches::Ref{Integer} # we might want to extend the number of branches 
    pert_wavenum::Integer = 5 # and only modify the phase, not the amplitude 
    dphase_max::NFr = 1.0 # maximum change in a wavenumber as a fraction of the mean magnitude 
    ast_autodiff::NFr = 1/32 # lead time at which to differentiate 
end
function strrep(dfpar::TBHDFParams)
    s = @sprintf("t0%d_tr%d_br%d_pwn%d_dpm%.1f", dfpar.init_time, dfpar.duration_trunk, dfpar.duration_branch, dfpar.pert_wavenum, dfpar.dphase_max)
    s = replace(s, "."=>"p")
    return s
end

mutable struct TBHDFScorecard{NFr<:Real} <: AbstractScorecard 
    rng::Random.AbstractRNG
    uatxs::Vector{Vector{NFr}} # values of u at x=pi/2 (middle of channel)
    duatxatt_dphis::Vector{NFr} # Auto-diff of uatx w.r.t. perturbation 
    function TBHDFScorecard{NFr}(seed::Integer) where NFr<:Real
        rng = Random.MersenneTwister(seed)
        uatxs = Vector{Vector{NFr}}([])
        duatxatt_dphis = zeros(NFr,0)
        return new(rng, uatxs, duatxatt_dphis)
    end
end

function extend_ensemble!(ens::Ensemble, scores::TBHDFScorecard, dfpar::TBHDFParams, tbhpar::TBHParams{NFr}) where NFr<:Real
    Nmem = enssize(ens)
    taproot = s->joinpath(ens.rootdir, "traj", s)
    history_filename = @sprintf("mem%d.jld2", Nmem+1)
    history_filepath = taproot(history_filename)
    if Nmem == 0 # spinup 
        sim = TBHSim(tbhpar)
        sim.u[2:3] .= 0.5
        synchronize!(sim,tbhpar)
        t_init = -NFr(dfpar.duration_spinup+dfpar.duration_trunk)
        pert = zeros(NFr,1)
        fdic_newmem = TBHFDIC{NFr}(t_init, nothing, pert, history_filepath)
    elseif Nmem == 1 # spun-up, now starting trunk
        t_init = -NFr(dfpar.duration_trunk)
        init_cond_filepath = ens.memlist[1].fdic.history_filepath
        pert = zeros(NFr,1)
        fdic_newmem = TBHFDIC{NFr}(t_init, init_cond_filepath, pert, history_filepath)
        u_init,t_init = jldopen(init_cond_filepath, "r") do f
            f["uoft"][:,end],f["toft"][end]
        end
        sim = TBHSim(tbhpar)
        sim.u .= u_init
    else
        t_init = NFr(0)
        init_cond_filepath = ens.memlist[2].fdic.history_filepath
        pert = [van_der_corput(NFr,dfpar.num_branches[])[Nmem-1] - 0.5]
        fdic_newmem = TBHFDIC{NFr}(t_init, ens.memlist[2].fdic.history_filepath, pert, history_filepath)
        u_init,t_init = jldopen(init_cond_filepath, "r") do f
            f["uoft"][:,end],f["toft"][end]
        end
        sim = TBHSim(tbhpar)
        sim.u .= u_init
    end
    function uatxattfun(dphi)
        # TODO make this function differentiable by modifying the type of sim.u to be Dual
        # Perturb the relevant wavenumber
        sintheta,costheta = sincos(2pi*dphi)
        uold = sim.u[1+dfpar.pert_wavenum.+[0,tbhpar.kmax]]
        unew = [costheta -sintheta; sintheta costheta]*uold
        sim.u[1+dfpar.pert_wavenum.+[0,tbhpar.kmax]] .= unew
        synchronize!(sim, tbhpar)
        uoft,toft = integrate!(sim, t_init, tbhpar, dfpar.duration_branch; outfile=fdic_newmem.history_filepath) 
        uatx = trajectorize(u->spec2gridpoint(u,NFr(pi)))(uoft)
        push!(scores.uatxs, uatx)
        uatxatt = uatx[1] #round(Integer,dfpar.ast_autodiff/tbhpar.dt)]
        return uatxatt
    end
    uatxatt = uatxattfun(fdic_newmem.pert[1])
    duatxatt_dphi = 0.0 #ForwardDiff.derivative(uatxattfun, fdic_newmem.pert[1])
    
    #duatxatt_dphi, uatxatt = autodiff(ForwardWithPrimal, Const(uatxattfun), Duplicated(fdic_newmem.pert[1], NFr(1.0)))
    push!(scores.duatxatt_dphis, duatxatt_dphi)

    # Update the databases
    Graphs.add_vertex!(ens.famtree)
    if Nmem > 0; Graphs.add_edge!(ens.famtree, Nmem, Nmem+1); end
    newmem = EnsembleMember{Integer}(round(Integer,t_init/tbhpar.dt), dfpar.duration_branch, fdic_newmem)
    push!(ens.memlist, newmem) 
    write_ensemble(ens, ens.rootdir)
    write_scorecard(scores, ens.rootdir)
end

function run_differential_test()
    todo = Dict{String,Bool}(
                             "overwrite" =>             1,
                             "run" =>                   1,
                             "plot" =>                  1,
                            )

    NFr = Float32
    tbhpar = TBHParams{NFr}(kmax=32)
    init_time = 0
    duration_spinup,duration_trunk,duration_branch = round.(Integer, [10.0, 2.0, 3.0]./tbhpar.dt)
    dfpar = TBHDFParams(; (; init_time, duration_spinup,duration_trunk,duration_branch)..., num_branches=Ref{Integer}(32), pert_wavenum=5, dphase_max=1.0, ast_autodiff=1/32)
    rootdir = joinpath(
                       "/Users/justinfinkel/Documents/postdoc_uchicago/resemble_data/PDEs1+1D/TruncatedBurgersHopf/2026-07-18/1",
                       strrep(tbhpar),
                       strrep(dfpar),
                      )
    mkpath(rootdir)
    trajdir = joinpath(rootdir, "traj")
    mkpath(trajdir)
    plotdir = joinpath(rootdir, "plot")
    mkpath(plotdir)
    if (!todo["overwrite"]) && isfile(joinpath(rootdir, "ensemble.jld2")) && isfile(joinpath(rootdir,"scorecard.jld2"))
        ens,scores = read_ensemble_scores(rootdir)
    else
        ens = Ensemble(Integer,rootdir)
        scores = TBHDFScorecard{NFr}(7921)
    end

    if todo["run"]
        while enssize(ens) < dfpar.num_branches[] + 2
            extend_ensemble!(ens, scores, dfpar, tbhpar)
        end
    end

    if todo["plot"]
        Nmem = enssize(ens)
        ens,scores = read_ensemble_scores(rootdir)
        asts_plot = 1 ./ reverse([2,4,8,16,32])
        Nast = length(asts_plot)
        tidxs_plot = round.(Integer, asts_plot./tbhpar.dt) .+ 1
        perts = zeros(NFr,dfpar.num_branches[])
        uatxs = zeros(NFr,(Nast,dfpar.num_branches[]))
        for i_branch = 1:dfpar.num_branches[]
            mem = i_branch + 2
            perts[i_branch] = ens.memlist[mem].fdic.pert[1]
            uatxs[:,i_branch] .= scores.uatxs[mem][tidxs_plot]
        end
        duatxs = uatxs .- uatxs[:,1:1]
        duatxlims = extrema(duatxs)
        pertlims = extrema(perts)
        fig = Figure(size=(400,100*Nast))
        lout = fig[1,1] = GridLayout()
        for iast = 1:Nast
            ax = Axis(
                      lout[iast,1]; 
                      theme_ax()...,
                      xlabel=@sprintf("δϕ%s", subscr(dfpar.pert_wavenum)), 
                      ylabel=@sprintf("%s1/%d",iast==1 ? "𝑡 = \n" : "", round(Integer,1/asts_plot[iast])), 
                      title=@sprintf("δ𝑢(π,𝑡)"),
                      ylabelrotation=0,yticklabelrotation=0,
                      xlabelvisible=(iast==Nast), xticklabelsvisible=(iast==Nast), titlevisible=(iast==1),
                      limits=(pertlims,duatxlims)
                     )

            scatter!(ax, perts, duatxs[iast,:]; color=:red, markersize=5)
        end
        for iast=1:Nast-1
            rowgap!(lout, iast, 0)
        end
        save(joinpath(plotdir,"response_uatx.png"), fig)
    end

end

function uatxattfun(dphi,u,wn,kmax,ix)
    # Perturb the relevant wavenumber
    sintheta,costheta = sincos(2pi*dphi)
    uold = u[1+wn.+[0,kmax]]
    unew = [costheta -sintheta; sintheta costheta]*uold
    u[1+wn.+[0,kmax]] .= unew
    #u .-= mean(u)
    uatxatt = u[ix]
    #sim.u[1+dfpar.pert_wavenum.+[0,tbhpar.kmax]] .= unew
    #synchronize!(sim, tbhpar)
    #uoft,toft = integrate!(sim, t_init, tbhpar, dfpar.duration_branch; outfile=fdic_newmem.history_filepath) 
    #uatx = trajectorize(u->spec2gridpoint(u,NFr(pi)))(uoft)
    #push!(scores.uatxs, uatx)
    #uatxatt = uatx[1] #round(Integer,dfpar.ast_autodiff/tbhpar.dt)]
    return uatxatt
end


function smalldifftest()
    xs = collect(range(0,2pi; length=33))
    u = sin.(xs) .+ sin.(3 .* xs)
    wn = 3
    kmax = 16
    ix = argmin(abs.(xs .- pi))
    f = dphi->uatxattfun(dphi,u,wn,kmax,ix)

    p = 0.1
    dp = 0.001
    du_dp_ad = ForwardDiff.derivative(f, p)
    du_dp_fd = (f(p+dp)-f(p-dp))/(2*dp)
    println("du_dp_ad = $(du_dp_ad), du_dp_fd = $(du_dp_fd)")
    return u, du_dp_ad, du_dp_fd
end


function mutfun(x,u,mutate=false)
    println("u' = ")
    display(u')
    if mutate
        v = u |> copy
        v .+= 72*x
        return v[3]
    else
        return u[3] + 72*x
    end
end

function muttest(mutate::Bool)
    u = collect(Real, range(0, 1; length=5))
    f = x->mutfun(x,u,mutate)
    z = Real(3.7)
    dz = Real(0.001)
    fofz = f(z)
    println("fofz = $(fofz)")
    dffd = (f(z+dz)-f(z-dz))/(2*dz)
    println("dffd = $(dffd)")
    dfad_ForwardDiff = ForwardDiff.derivative(f, z)
    println("f = $(fofz), dffd = $(dffd), dfad_ForwardDiff = $(dfad_ForwardDiff))")
    #dfad_Enzyme,f_Enzyme = autodiff(ForwardWithPrimal, Const(f), Duplicated(z,1.0))
    #println("dfad_Enzyme = $(dfad_Enzyme), f_Enzyme = $(f_Enzyme)")
end
