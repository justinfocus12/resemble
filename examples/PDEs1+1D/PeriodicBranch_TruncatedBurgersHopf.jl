include("./TruncatedBurgersHopf.jl")
include("../../src/PeriodicBranch.jl")


Base.@kwdef struct TBHPeriodicBranchFDIC{NFr<:Real} <: AbstractMemberFDIC 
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
    tsnaps = fdic.t_init .+ fdic.dtsnap.*collect(0:(fdic.Nsnap-1))
    Nstep_persnap = ceil(Int64, fdic.dtsnap/phpm.dtstep_default)
    usnaps = zeros(NFr, (2*phpm.kmax+1,fdic.Nsnap))
    u_term = zeros(NFr, 2*phpm.kmax+1)
    t_term = Ref{NFr}(0)
    function Rsnaps_S_fun(pert)
        u_init_pert = perturb(u_init, pert, fdic.pert_wavenum)
        Rsnaps,sim = integrate_and_observe!(usnaps, intensity_fun, u_init_pert, fdic.t_init, NFr(phpm.dtstep_default), Nstep_persnap, 0, phpm)
        S = severity_from_intensity(Rsnaps)
        u_term .= sim.u
        t_term[] = sim.t[]
        return vcat(Rsnaps,S)
    end
    use_Enz::Bool = 1
    if use_Enz
        dRsnaps_dS,Rsnaps_S = Enz.autodiff(Enz.ForwardWithPrimal, Enz.Const(Rsnaps_S_fun), Enz.Duplicated(fdic.pert, NFr(1)))
    else
        Rsnaps_S = Rsnaps_S_fun(fdic.pert)
        dRsnaps_dS = zeros(fdic.Nsnap+1)
    end
    #@infiltrate
    #error()
    # ---------- save the simulation --------------
    mkpath(dirname(fdic.traj_filepath))
    jldopen(fdic.traj_filepath, "w") do f
        f["usnaps"] = usnaps
        f["tsnaps"] = tsnaps
    end
    # ---------- save the end state --------------
    mkpath(dirname(fdic.term_cond_filepath))
    jldopen(fdic.term_cond_filepath, "w") do f
        f["u"] = u_term
        f["t"] = t_term[] 
    end
    #R = spec2gridpoint(usnaps, NFr(pi))
    return (
            dRsnaps_dS[1:fdic.Nsnap],
            Rsnaps_S[1:fdic.Nsnap],
            dRsnaps_dS[fdic.Nsnap+1],
            Rsnaps_S[fdic.Nsnap+1]
           )
end

function intensity_fun(u::Vector{NFr}) where {NFr<:Real}
    return spec2gridpoint(u,NFr(pi))^2/2
end

function severity_from_intensity(R::Vector{NFr}) where NFr<:Real
    return maximum(R)
end

function snaps_of_member(memb::EnsembleMember)
    fdic = memb.fdic
    ssnaps = memb.sime_init .+ collect(0:(fdic.Nsnap-1))
    tsnaps = fdic.t_init .+ fdic.dtsnap.*collect(0:(fdic.Nsnap-1))
    return ssnaps,tsnaps
end


function perturb!(u::Vector{NFr}, pert::NFr, pert_wavenum::Int64) where NFr<:Real
    # perturb the initial condition 
    kmax = div(length(u),2)
    dphi = pert * 2*pi
    sintheta,costheta = sincos(dphi)
    uold = u[(1+pert_wavenum).+[0,kmax]]
    unew = [costheta -sintheta; sintheta costheta]*uold
    u[(1+pert_wavenum).+[0,kmax]] .= unew
end

function perturb(u::Vector{NFr}, pert::NFr, pert_wavenum::Int64) where NFr<:Real
    unew = zero(u)
    unew .= u
    perturb!(unew, pert, pert_wavenum)
    return unew
end

function build_fdic_from_ancestor(fdic_anc::TBHPeriodicBranchFDIC{NFr}, Nsnap::Int64, Nmemb::Int64, pert::NFr, alpm::PeriodicBranchParams{NFr}, phpm::TBHParams{NFr}) where NFr<:Real
    args = (;
            pert=pert, 
            pert_wavenum=fdic_anc.pert_wavenum,
            Nsnap=Nsnap,
            dtsnap=fdic_anc.dtsnap,
            t_init=fdic_anc.t_init + (alpm.Nsnap_interwhorl-1)*fdic_anc.dtsnap,
            init_cond_filepath=fdic_anc.term_cond_filepath,
            traj_filepath=joinpath(dirname(fdic_anc.traj_filepath), "..", "memb$(Nmemb+1).jld2"),
            term_cond_filepath=joinpath(dirname(fdic_anc.term_cond_filepath), "memb$(Nmemb+1).jld2")
           )
    return TBHPeriodicBranchFDIC{NFr}(; args...)
end

function run_PeriodicBranch_TBH()
    todo = Dict{String,Bool}(
                             "overwrite" =>             1,
                             "run" =>                   1,
                             "plot" =>                  1,
                            )

    computer = "jflaptop"
    NFr = Float32
    phpm = TBHParams{NFr}(kmax=32)
    dtsnap = 1//60
    # ---- bespoke parameters ------
    pert_wavenum = 8
    args = (;
            pert_scale=NFr(0.1),
            sime_root=0,
            Nsnap_trunk=Int64((36)/dtsnap) + 1,
            Nsnap_branch=Int64(3/dtsnap) + 1, 
            Nbranch=Ref{Int64}(4),
            Nsnap_interwhorl=Int64(5/dtsnap) + 1,
            Nwhorl=Ref{Int64}(3), 
           )
    alpm = PeriodicBranchParams{NFr}(; args...)
    exptdir = let
        if computer == "jflaptop"
            "/Users/justinfinkel/Documents/postdoc_uchicago/resemble_data/PDEs1+1D/TruncatedBurgersHopf/2026-07-30/1"
        elseif computer == "dsicluster"
            "/net/scratch/jfinkel/resemble/PDEs1+1D/TruncatedBurgersHopf/2026-07-21/2"
        end
    end
    # ------------------------------
    rootdir = joinpath(exptdir, slug(phpm), slug(alpm), @sprintf("pwn%d", pert_wavenum))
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
                pert_wavenum=pert_wavenum, 
                Nsnap=alpm.Nsnap_trunk, 
                dtsnap=dtsnap, 
                t_init=NFr(0), 
                init_cond_filepath=init_cond_filepath, 
                traj_filepath=joinpath(trajdir,"memb1","traj.jld2"),
                term_cond_filepath=joinpath(trajdir,"memb1","term_cond.jld2")
               )
        fdic_root = TBHPeriodicBranchFDIC(; args...)
        ense,scrd = initialize_ensemble(fdic_root, alpm, phpm)
        save_algo_state(ense, scrd, rootdir)
    end

    if todo["run"]
        while enssize(ense) < fullsize(alpm)
            println("Ensemble is $(enssize(ense))/$(fullsize(alpm)) grown")
            extend_ensemble!(ense, scrd, alpm, phpm)
            save_algo_state(ense, scrd, rootdir)
        end
    end

    if todo["plot"]
        Nmemb = enssize(ense)
        # ---------------------- Hovmollers -----------------------
        membs_to_hov = Vector{Int64}([])
        for memb = membs_to_hov
            plot_hov_trace(ense.memlist[memb].fdic.traj_filepath, joinpath(plotdir, "hov_memb$(memb).png"); obsfun=intensity_fun, obsfunlabel="(½)𝑢(π,𝑡)²", obsfunlims=(0,maximum(scrd.Ss)))
        end
        # ---------------------- Responses ------------------------
        # This is only for the first whorl 
        ense,scrd = load_algo_state(rootdir)
        # Plot responses to perturbations at various lead times 
        ssnaps_trunk,tsnaps_trunk = snaps_of_member(ense.memlist[1])
        ssnaps_branch,tsnaps_branch= snaps_of_member(ense.memlist[2])
        sidx_resp = round.(Int64,collect(range(1, alpm.Nsnap_branch; length=6)))
        # Timeseries
        fig = Figure(size=(400,200))
        lout = fig[1,1] = GridLayout()
        ax = Axis(lout[1,1]; xlabel="𝑡", ylabel="(½)𝑢(π,𝑡)²")
        tlo = 2*tsnaps_branch[1] - tsnaps_branch[end]
        thi = tsnaps_branch[end]
        for memb = vcat(3:(2+alpm.Nbranch[]), [1,2])
            lineargs = (memb in [1,2] ? (; color=:black) : (; color=:grey79))
            lines!(ax, (memb==1 ? tsnaps_trunk : tsnaps_branch), scrd.Rs[memb]; lineargs...)
            if memb==1
                vlines!(ax, tsnaps_trunk[end]; color=:red)
            elseif memb==2
                vlines!(ax, tsnaps_branch[sidx_resp]; color=:dodgerblue)
            end
        end
        xlims!(ax, tlo, thi)
        save(joinpath(plotdir,"spaghetti_whorl1.png"), fig)

        # ------------------------------------------------------

        Ntresp = length(sidx_resp)
        Rs = reduce(hcat, scrd.Rs[2:(2+alpm.Nbranch[])])# .- scrd.Rs[2]
        Ss = scrd.Ss[2:(2+alpm.Nbranch[])] #.- scrd.Ss[2]
        dRs = Rs .- Rs[:,1]
        dRlims = maximum(abs.(dRs)) .* (-1,1)
        dSs = Ss .- Ss[1]
        dphases = scrd.perts[2:(2+alpm.Nbranch[])]
        pertlims = extrema(dphases)
        ddphase = alpm.pert_scale/20

        fig = Figure(size=(400,100*(1+Ntresp)))
        lout = fig[1,1] = GridLayout()
        for itresp = 1:Ntresp
            ax = Axis(
                      lout[itresp,1]; 
                      theme_ax()...,
                      ylabel=@sprintf("%s%.2f",itresp==1 ? "𝑡 = \n" : "", tsnaps_branch[sidx_resp[itresp]]), 
                      xlabel=@sprintf("δϕ%s", subscr(pert_wavenum)), 
                      title=@sprintf("δ𝑢(π,𝑡)"),
                      ylabelrotation=0,yticklabelrotation=0,
                      xticklabelsvisible=(itresp==Ntresp), xlabelvisible=(itresp==Ntresp), titlevisible=(itresp==1),
                      limits=(pertlims,extrema(dRs[sidx_resp[itresp],:]))
                     )

            scatter!(ax, dphases, dRs[sidx_resp[itresp],:]; color=:red, markersize=6)
            hlines!(ax, 0; linestyle=:solid, color=:red, alpha=0.5)
            vlines!(ax, 0; linestyle=:solid, color=:grey79)
            for i_branch = 1:alpm.Nbranch[]
                i_memb = i_branch + 1
                lines!(ax, dphases[i_branch].+ddphase.*[-1,1], dRs[sidx_resp[itresp],i_branch].+(ddphase*scrd.dRs[i_memb][sidx_resp[itresp]]).*[-1,1]; color=:firebrick, linewidth=0.5)
            end
        end
        # Now the maximum 
        ax = Axis(lout[Ntresp+1,1]; theme_ax()...,
                  xlabel=@sprintf("δϕ%s", subscr(pert_wavenum)), 
                  title="maxₜ(½)𝑢(π,𝑡)²",
                  ylabel=@sprintf("𝑡 = 𝑡*\n= argmaxₜ(½)𝑢(π,t)²"), ylabelrotation=0, yticklabelrotation=0,
                  limits=(pertlims,extrema(Ss)))

        scatter!(ax, dphases, Ss; color=:red, markersize=6)
        hlines!(ax, Ss[1]; color=:red, linestyle=:solid, alpha=0.5)
        vlines!(ax, 0; linestyle=:solid, color=:grey79)
        for i_branch = 1:alpm.Nbranch[]
            i_memb = i_branch + 1
            lines!(ax, dphases[i_branch].+ddphase.*[-1,1], scrd.Ss[i_memb].+(ddphase*scrd.dSs[i_memb]).*[-1,1]; color=:firebrick, linewidth=0.5)
        end

        for itresp=1:Ntresp-1
            rowgap!(lout, itresp, 0)
        end
        rowgap!(lout, Ntresp, 10)
        save(joinpath(plotdir,"response_RsSs_whorl1.png"), fig)
        
    end
end



