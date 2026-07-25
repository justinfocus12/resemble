include("./TruncatedBurgersHopf.jl")

#using Enzyme: autodiff, Forward, ForwardWithPrimal, Const, Duplicated
#using ForwardDiff: Dual, derivative

Base.@kwdef struct TBHMiniBranchParams{NFr<:Real} <: AbstractAlgoParams
    clock_init::Clock{2}
    dclock_spinup::Clock{2}
    Nstep_persnap::Int64
    Nsnap_trunk::Int64
    Nsnap_branch::Int64
    Nbranch::Ref{Int64} # we might want to extend the number of branches 
    pert_wavenum::Int64 = 5 # and only modify the phase, not the amplitude 
    dphase_max::NFr = 1.0 # maximum change in a wavenumber as a fraction of the mean magnitude 
    snap_targets::Vector{Int64} # how many steps past branch is the target time 
end
function strrep(difpar::TBHMiniBranchParams)
    s = @sprintf("it%d-%d_su%d-%d_tr%d_br%d_pwn%d_dpm%.1f", difpar.clock_init.positions..., difpar.dclock_spinup.positions..., difpar.Nsnap_trunk, difpar.Nsnap_branch, difpar.pert_wavenum, difpar.dphase_max)
    s = replace(s, "."=>"p")
    return s
end

struct TBHFDIC{NFr<:Real} <: AbstractMemberFDIC 
    t_init::NFr
    init_cond_filepath::Union{Nothing,String} # this might be perturbed before running the simulation
    traj_filepath::String # trajectory (maybe reduced version) 
    term_cond_filepath::String # Restart file 
    # We don't specify the time step or number of steps here, since both might be adaptively determined in simulation. 
end

mutable struct TBHMiniBranchScorecard{NFr<:Real} <: AbstractScorecard 
    rng::Random.AbstractRNG
    uatxs::Vector{Vector{NFr}} # values of u at x=pi/2 (middle of channel)
    dphases::Vector{NFr} # the perturbations 
    uatxs_dif::Vector{NFr} # Auto-diff of uatx w.r.t. perturbations. 
    function TBHMiniBranchScorecard{NFr}(difpar::TBHMiniBranchParams, seed::Int64) where NFr<:Real
        rng = Random.MersenneTwister(seed)
        uatxs = Vector{Vector{NFr}}([])
        dphases = Vector{NFr}([])
        uatxs_dif = zeros(NFr,length(difpar.snap_targets))
        return new(rng, uatxs, dphases, uatxs_dif)
    end
end

function extend_ensemble!(ens::Ensemble, scores::TBHMiniBranchScorecard, difpar::TBHMiniBranchParams, tbhpar::TBHParams{NFr}) where NFr<:Real
    # TODO migrate and generalize this function 
    Nmem = enssize(ens)
    taproot = s->joinpath(ens.rootdir, "traj", s)
    history_filename = @sprintf("mem%d.jld2", Nmem+1)
    history_filepath = taproot(history_filename)
    sim = TBHSim(tbhpar, deepcopy(difpar.clock_init))
    if Nmem == 0 # spinup + trunk
        Random.rand!(scores.rng, @view(sim.u[2:3]), Float64)
        synchronize!(sim,tbhpar)
        pert = zeros(NFr,1)
        fdic_newmem = TBHFDIC{NFr}(
                                   addclocks(difpar.clock_init, difpar.dclock_spinup), 
                                   difpar.Nstep_persnap,
                                   difpar.Nsnap_trunk,
                                   nothing,
                                   pert,
                                   history_filepath
                                  )
                                   
    else
        init_cond_filepath = ens.memlist[1].fdic.history_filepath
        pert = [van_der_corput(NFr,difpar.Nbranch[])[Nmem] - 0.5]
        jldopen(init_cond_filepath, "r") do f
            sim.u .= f["uoft"][:,end]
            sim.clock.positions .= f["clockpositions"][:,end]
        end
        fdic_newmem = TBHFDIC{NFr}(
                                   sim.clock,
                                   difpar.Nstep_persnap,
                                   difpar.Nsnap_branch,
                                   init_cond_filepath,
                                   pert,
                                   history_filepath
                                  )
    end
    function integrate_with_observables(dphase)
        # Perturb the relevant wavenumber
        sintheta,costheta = sincos(2pi*dphase)
        uold = sim.u[1+difpar.pert_wavenum.+[0,tbhpar.kmax]]
        unew = [costheta -sintheta; sintheta costheta]*uold
        sim.u[1+difpar.pert_wavenum.+[0,tbhpar.kmax]] .= unew
        synchronize!(sim, tbhpar)
        uoft,cloft = integrate!(sim, tbhpar; clock_first_snap=fdic_newmem.clock_first_snap, Nsnap=fdic_newmem.Nsnap, Nstep_persnap=fdic_newmem.Nstep_persnap, outfile=fdic_newmem.history_filepath) 
        uatx = trajectorize(u->spec2gridpoint(u,NFr(pi)))(uoft)
        return uatx
    end
    println("Pre-integrate_with_observables")
    uatx = integrate_with_observables(fdic_newmem.pert[1])
    println("Post--integrate_with_observables")
    uatx_dif = 0.0 # derivative(integrate_with_observables, fdic_newmem.pert[1])
    
    #duatxatt_dphi, uatxatt = autodiff(ForwardWithPrimal, Const(uatxattfun), Duplicated(fdic_newmem.pert[1], NFr(1.0)))

    # Update the databases
    push!(scores.uatxs, uatx)
    push!(scores.uatxs_dif, uatx_dif)
    push!(scores.dphases, fdic_newmem.pert[1])
    Graphs.add_vertex!(ens.famtree)
    if Nmem > 0; Graphs.add_edge!(ens.famtree, Nmem, Nmem+1); end
    snap_init = (Nmem == 0 ? 0 : ens.memlist[1].snap_init+ens.memlist[1].Nsnap)
    newmem = EnsembleMember(snap_init, fdic_newmem.Nsnap, fdic_newmem)
    push!(ens.memlist, newmem) 
    write_ensemble(ens, ens.rootdir)
    write_scorecard(scores, ens.rootdir)
end

function run_differential_test()
    todo = Dict{String,Bool}(
                             "overwrite" =>             0,
                             "run" =>                   0,
                             "plot" =>                  1,
                            )

    computer = "jflaptop"
    NFr = Float32
    tbhpar = TBHParams{NFr}(kmax=32)
    clock_init = Clock(tbhpar)
    dclock_spinup = Clock(tbhpar)
    dclock_spinup.positions .= [12, 0]
    dtsnap = 1//20
    Nstep_persnap = round(Int64, dtsnap * tbhpar.dtstep_inv)
    Nsnap_trunk = round(Int64, 7/dtsnap)
    Nsnap_branch = round(Int64, 10/dtsnap)
    Nbranch = Ref{Int64}(32)
    snap_targets = round.(Int64, [1/20,1/10,1/5,1,1.5,2.0]./dtsnap)
    difpar = TBHMiniBranchParams(; (; clock_init, dclock_spinup, Nstep_persnap, Nsnap_trunk, Nsnap_branch, Nbranch, snap_targets)...)
    exptdir = let
        if computer == "jflaptop"
            "/Users/justinfinkel/Documents/postdoc_uchicago/resemble_data/PDEs1+1D/TruncatedBurgersHopf/2026-07-22/1"
        elseif computer == "dsicluster"
            "/net/scratch/jfinkel/resemble/PDEs1+1D/TruncatedBurgersHopf/2026-07-21/2"
        end
    end
    rootdir = joinpath(
                       exptdir,
                       strrep(tbhpar),
                       strrep(difpar),
                      )
    mkpath(rootdir)
    trajdir = joinpath(rootdir, "traj")
    mkpath(trajdir)
    plotdir = joinpath(rootdir, "plot")
    mkpath(plotdir)
    if (!todo["overwrite"]) && isfile(joinpath(rootdir, "ensemble.jld2")) && isfile(joinpath(rootdir,"scorecard.jld2"))
        ens,scores = read_ensemble_scores(rootdir)
    else
        ens = Ensemble(rootdir)
        scores = TBHMiniBranchScorecard{NFr}(difpar, 7921)
    end

    if todo["run"]
        while enssize(ens) < difpar.Nbranch[] + 1
            @show enssize(ens)
            extend_ensemble!(ens, scores, difpar, tbhpar)
        end
    end

    if todo["plot"]
        Nmem = enssize(ens)
        ens,scores = read_ensemble_scores(rootdir)
        perts = zeros(NFr,difpar.Nbranch[])
        Ntgt = length(difpar.snap_targets)
        uatxs = zeros(NFr,(Ntgt,difpar.Nbranch[]))
        for i_branch = 1:difpar.Nbranch[]
            mem = i_branch + 1
            perts[i_branch] = scores.dphases[mem] #ens.memlist[mem].fdic.pert[1]
            uatxs[:,i_branch] .= scores.uatxs[mem][difpar.snap_targets]
        end
        duatxs = uatxs .- uatxs[:,1:1]
        duatxlims = extrema(duatxs)
        pertlims = extrema(perts)

        # Timeseries
        fig = Figure(size=(400,200))
        lout = fig[1,1] = GridLayout()
        ax = Axis(lout[1,1]; xlabel="𝑡", ylabel="𝑢(π,𝑡)")
        tlo = thi = 0.0
        for mem = vcat(2:Nmem, 1)
            lineargs = (mem==1 ? (; color=:black, linestyle=(:dash,:dense)) : (; color=:grey79))
            toft = dtsnap .* (ens.memlist[mem].snap_init .+ collect(0:ens.memlist[mem].Nsnap))
            lines!(ax, toft, scores.uatxs[mem]; lineargs...)
            if mem==1
                vlines!(ax, toft[end]; color=:red)
                tlo = toft[1]
            elseif mem==2
                vlines!(ax, toft[difpar.snap_targets]; color=:dodgerblue)
                thi = toft[difpar.snap_targets[end]]
            end
        end
        xlims!(ax, tlo, thi)
        save(joinpath(plotdir,"spaghetti.png"), fig)

        fig = Figure(size=(400,100*Ntgt))
        lout = fig[1,1] = GridLayout()
        for itgt = 1:Ntgt
            ax = Axis(
                      lout[itgt,1]; 
                      theme_ax()...,
                      xlabel=@sprintf("δϕ%s", subscr(difpar.pert_wavenum)), 
                      ylabel=@sprintf("%s%.2f",itgt==1 ? "𝑡 = \n" : "", dtsnap*snap_targets[itgt]), 
                      title=@sprintf("δ𝑢(π,𝑡)"),
                      ylabelrotation=0,yticklabelrotation=0,
                      xlabelvisible=(itgt==Ntgt), xticklabelsvisible=(itgt==Ntgt), titlevisible=(itgt==1),
                      limits=(pertlims,duatxlims)
                     )

            scatter!(ax, perts, duatxs[itgt,:]; color=:red, markersize=5)
        end
        for itgt=1:Ntgt-1
            rowgap!(lout, itgt, 0)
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
    #sim.u[1+difpar.pert_wavenum.+[0,tbhpar.kmax]] .= unew
    #synchronize!(sim, tbhpar)
    #uoft,toft = integrate!(sim, t_init, tbhpar, difpar.duration_branch; outfile=fdic_newmem.history_filepath) 
    #uatx = trajectorize(u->spec2gridpoint(u,NFr(pi)))(uoft)
    #push!(scores.uatxs, uatx)
    #uatxatt = uatx[1] #round(Integer,difpar.ast_autodiff/tbhpar.dt)]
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
