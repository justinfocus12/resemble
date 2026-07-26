include("./TruncatedBurgersHopf.jl")
include("../../src/MiniBranch.jl")

#using Enzyme: autodiff, Forward, ForwardWithPrimal, Const, Duplicated
#using ForwardDiff: Dual, derivative

Base.@kwdef struct TBHMiniBranchFDIC{NFr<:Real} <: AbstractMemberFDIC 
    # forcing, duration
    pert::NFr 
    pert_wavenum::Int64
    Nsnap::Int64
    dtsnap::Rational{Int64}
    # initial conditions 
    t_init::NFr
    init_cond_filepath::Union{Nothing,String} # this might be perturbed before running the simulation
    traj_filepath::String # trajectory (maybe reduced version) 
    term_cond_filepath::String # Restart file 
end

function integrate_and_observe(phpm::TBHParams{NFr}, fdic::TBHMiniBranchFDIC{NFr}) where NFr<:Real
    u_init = jldopen(fdic.init_cond_filepath,"r") do f
        return f["u"]
    end
    perturb!(u_init, fdic.pert, fdic.pert_wavenum)
    Nstep = ceil(Int64, ((fdic.Nsnap-1)*fdic.dtsnap) // phpm.dtstep_default)
    tsnaps = fdic.t_init .+ fdic.dtsnap.*collect(0:(fdic.Nsnap-1))
    # ---------- run the simulation ---------------
    sim,usnaps = integrate(u_init, fdic.t_init, NFr(phpm.dtstep_default), Nstep, tsnaps, phpm)
    # ---------- save the simulation --------------
    mkpath(dirname(fdic.traj_filepath))
    jldopen(fdic.traj_filepath, "w") do f
        f["usnaps"] = usnaps
        f["tsnaps"] = tsnaps
    end
    # ---------- save the end state --------------
    mkpath(dirname(fdic.term_cond_filepath))
    jldopen(fdic.term_cond_filepath, "w") do f
        f["u"] = sim.u
        f["t"] = sim.t[]
    end
    R = spec2gridpoint(usnaps, NFr(pi))
    return R
end

function severity_from_intensity(R::Vector{NFr}) where NFr<:Real
    return maximum(R)
end

function perturb!(u::Vector{NFr}, pert::NFr, pert_wavenum::Int64) where NFr<:Real
    # perturb the initial condition 
    kmax = div(length(u),2)
    dphi = 2*pi*pert
    sintheta,costheta = sincos(2pi*dphi)
    uold = u[1+pert_wavenum.+[0,kmax]]
    unew = [costheta -sintheta; sintheta costheta]*uold
    u[1+pert_wavenum.+[0,kmax]] .= unew
    return 
end

function build_fdic_from_ancestor(fdic_anc::TBHMiniBranchFDIC{NFr}, Nmem::Int64, pert::NFr, alpm::MiniBranchParams{NFr}, phpm::TBHParams{NFr}) where NFr<:Real
    args = (;
            pert=pert, 
            pert_wavenum=fdic_anc.pert_wavenum,
            Nsnap=alpm.Nsnap_branch,
            dtsnap=fdic_anc.dtsnap,
            t_init=fdic_anc.t_init + (alpm.Nsnap_trunk-1)*fdic_anc.dtsnap,
            init_cond_filepath=fdic_anc.term_cond_filepath,
            traj_filepath=joinpath(dirname(fdic_anc.traj_filepath), "memb$(Nmem+1).jld2"),
            term_cond_filepath=joinpath(dirname(fdic_anc.term_cond_filepath), "memb$(Nmem+1).jld2")
           )
    return TBHMiniBranchFDIC{NFr}(; args...)
end

function run_MiniBranch_TBH()
    todo = Dict{String,Bool}(
                             "overwrite" =>             1,
                             "run" =>                   1,
                             "plot" =>                  0,
                            )

    computer = "jflaptop"
    NFr = Float32
    phpm = TBHParams{NFr}(kmax=32)
    dtsnap = 1//20
    args = (;
            sime_root=0,
            Nsnap_trunk=Int64(12/dtsnap) + 1,
            Nsnap_branch=Int64(3/dtsnap) + 1, 
            Nbranch=Ref{Int64}(4)
           )
    alpm = MiniBranchParams{NFr}(; args...)
    exptdir = let
        if computer == "jflaptop"
            "/Users/justinfinkel/Documents/postdoc_uchicago/resemble_data/PDEs1+1D/TruncatedBurgersHopf/2026-07-26/1"
        elseif computer == "dsicluster"
            "/net/scratch/jfinkel/resemble/PDEs1+1D/TruncatedBurgersHopf/2026-07-21/2"
        end
    end
    rootdir = joinpath(exptdir, slug(phpm), slug(alpm))
    mkpath(rootdir)
    trajdir = joinpath(rootdir, "traj")
    mkpath(trajdir)
    plotdir = joinpath(rootdir, "plot")
    mkpath(plotdir)
    if (!todo["overwrite"]) && isfile(joinpath(rootdir, "ensemble.jld2")) && isfile(joinpath(rootdir,"scorecard.jld2"))
        ense,scrd = load_algo_state(rootdir)
    else
        # TODO find an initial condition from a DS, for example 
        init_cond_filepath = joinpath(trajdir,"preroot.jld2")
        rng = Random.MersenneTwister(4766)
        u_init = zeros(NFr, 2*phpm.kmax+1)
        Random.rand!(rng, @view(u_init[2:3]))
        jldopen(init_cond_filepath,"w") do f
            f["u"] = u_init
            f["t"] = NFr(0.0)
        end
        args = (;
                pert=NFr(0),
                pert_wavenum=4, 
                Nsnap=alpm.Nsnap_trunk, 
                dtsnap=dtsnap, 
                t_init=NFr(0), 
                init_cond_filepath=init_cond_filepath, 
                traj_filepath=joinpath(trajdir,"memb1","traj.jld2"),
                term_cond_filepath=joinpath(trajdir,"memb1","term_cond.jld2")
               )
        fdic_root = TBHMiniBranchFDIC(; args...)
        ense,scrd = initialize_ensemble(fdic_root, alpm, phpm)
        save_algo_state(ense, scrd, rootdir)
    end

    if todo["run"]
        while enssize(ense) < alpm.Nbranch[] + 1
            @show enssize(ense)
            extend_ensemble!(ense, scrd, alpm, phpm)
            save_algo_state(ense, scrd, rootdir)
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
            toft = dtsnap .* (ens.memlist[mem].snap_init .+ collect(0:(ens.memlist[mem].Nsnap-1)))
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



