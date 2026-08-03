include("./TruncatedBurgersHopf.jl")
include("../../src/PeriodicBranch.jl")


Base.@kwdef struct TBHPeriodicBranchFDIC{NFr<:Real} <: AbstractMemberFDIC 
    # forcing, duration
    pert::NFr 
    pert_wavenum::Int64
    Nsnap::Int64
    dtsnap::Rational{Int64}
    # initial conditions 
    t_init::Rational{Int64}
    init_cond_filepath::Union{Nothing,String} # this might be perturbed before running the simulation
    traj_filepath::String # trajectory (maybe reduced version) 
    term_cond_filepath::String # Restart file 
end


function integrate_and_observe(phpm::TBHParams{NFr}, fdic::TBHPeriodicBranchFDIC{NFr}) where NFr<:Real
    u_init = jldopen(fdic.init_cond_filepath,"r") do f
        return f["u"]
    end
    tsnaps = fdic.t_init .+ fdic.dtsnap.*collect(0:(fdic.Nsnap-1))
    Nstep_persnap = ceil(Int64, fdic.dtsnap/phpm.dtstep_default)
    usnaps = zeros(NFr, (2*phpm.kmax+1,fdic.Nsnap))
    u_term = zeros(NFr, 2*phpm.kmax+1)
    function Rsnaps_S_fun(pert)
        u_init_pert = perturb(u_init, pert, fdic.pert_wavenum)
        Rsnaps,sim = integrate_and_observe!(usnaps, intensity_fun, u_init_pert, NFr(fdic.t_init), NFr(phpm.dtstep_default), Nstep_persnap, 0, phpm)
        S = severity_from_intensity(Rsnaps)
        u_term .= sim.u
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
        f["t"] = tsnaps[fdic.Nsnap]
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

function build_fdic_from_parent(fdic_anc::TBHPeriodicBranchFDIC{NFr}, Nsnap::Int64, Nmemb::Int64, pert::NFr, alpm::PeriodicBranchParams{NFr}, phpm::TBHParams{NFr}) where NFr<:Real
    args = (;
            pert=pert, 
            pert_wavenum=fdic_anc.pert_wavenum,
            Nsnap=Nsnap,
            dtsnap=fdic_anc.dtsnap,
            t_init=fdic_anc.t_init + (fdic_anc.Nsnap-1)*fdic_anc.dtsnap,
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
    pert_wavenum = 2
    duration_spinup = Rational{Int64}(36)
    args = (;
            pert_scale=NFr(0.005),
            sime_root=0,
            Nsnap_trunk=Int64(5/dtsnap) + 1,
            Nsnap_branch=Int64(3/dtsnap) + 1, 
            Nbranch=Ref{Int64}(48),
            Nwhorl=Ref{Int64}(5), 
           )
    alpm = PeriodicBranchParams{NFr}(; args...)
    exptdir = let
        if computer == "jflaptop"
            "/Users/justinfinkel/Documents/postdoc_uchicago/resemble_data/PDEs1+1D/TruncatedBurgersHopf/2026-08-03/1"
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
        Nstep_spinup = round(Int64, duration_spinup/phpm.dtstep_default)
        t_spinup_init = -duration_spinup
        t_spinup_term = t_spinup_init + Nstep_spinup*phpm.dtstep_default
        sim_spinup,usnaps_spinup = integrate(u_init, NFr(t_spinup_init), NFr(phpm.dtstep_default), Nstep_spinup, Int64(dtsnap/phpm.dtstep_default), 0, phpm)
        jldopen(init_cond_filepath,"w") do f
            f["u"] = sim_spinup.u
            f["t"] = t_spinup_term
        end
        args = (;
                pert=NFr(0),
                pert_wavenum=pert_wavenum, 
                Nsnap=alpm.Nsnap_trunk, 
                dtsnap=dtsnap, 
                t_init=t_spinup_term,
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
        born_rule = first
        Nmemb = enssize(ense)
        # ---------------------- Hovmollers -----------------------
        membs_to_hov = Vector{Int64}([])
        for memb = membs_to_hov
            plot_hov_trace(ense.memlist[memb].fdic.traj_filepath, joinpath(plotdir, "hov_memb$(memb).png"); obsfun=intensity_fun, obsfunlabel="(½)𝑢(π,𝑡)²", obsfunlims=(0,maximum(scrd.Ss)))
        end
        # ---------------------- Responses ------------------------
        thmax = theme_ax()
        ense,scrd = load_algo_state(rootdir)
        Nwhorl = num_whorls(ense.famtree)
        Ntresp = 3
        dphases = alpm.pert_scale/alpm.Nbranch[].* [-1,1]
        Rlims = reduce((EE,VV)->(min(EE[1],minimum(VV)),max(EE[2],maximum(VV))), scrd.Rs; init=(Inf,-Inf))
        Slims = extrema(scrd.Ss)
        DRs,DSs = assemble_responses(scrd, ense, alpm)
        DRabslim = mapslices(nanmax, abs.(DRs); dims=(2,3))[:,1,1]
        DSabslim = nanmax(abs.(DSs))
        DSlims = DSabslim.*(-1,1)

        fig = Figure(size=(1000,800))
        lout = fig[1,1] = GridLayout()
        for whorl = 1:Nwhorl
            whmembs = whorl_members(ense.famtree, whorl)
            ssnaps1,tsnaps1 = snaps_of_member(ense.memlist[born_rule(whmembs)])
            t0 = tsnaps1[1]
            tsnaps1 .-= t0
            # Collect intensities and severities associated with this whorl only 
            Rstack = hcat(scrd.Rs[whmembs]...)
            dRstack = hcat(scrd.dRs[whmembs]...)
            DRstack = Rstack .- scrd.Rs[born_rule(whmembs)]
            Sstack = vcat(scrd.Ss[whmembs]...)
            dSstack = hcat(scrd.dSs[whmembs]...)
            DSstack = Sstack .- scrd.Ss[born_rule(whmembs)]
            pertstack = vcat(scrd.perts[whmembs])

            ax1 = Axis(lout[1,whorl]; thmax..., xlabel=@sprintf("𝑡−%.1f",t0), ylabel="𝑅(𝑡)=\n(½)𝑢(π,𝑡)²", ylabelrotation=0, ylabelvisible=(whorl==1), yticklabelsvisible=(whorl==1), xlabelvisible=false, xticklabelsvisible=false, limits=((tsnaps1[1],tsnaps1[end]), Rlims))
            ax2 = Axis(lout[2,whorl]; thmax..., xlabel=@sprintf("𝑡−%.1f",t0), ylabel="δ𝑆=\nδ[maxₜ𝑅(𝑡)]", ylabelrotation=0, ylabelvisible=(whorl==1), yticklabelsvisible=(whorl==1), xlabelvisible=true, limits=((tsnaps1[1],tsnaps1[end]), DSlims))
            tidx_resp = round.(Int64, range(1, length(tsnaps1); length=Ntresp+2)[2:end-1])
            for i_memb = reverse(1:length(whmembs))
                memb = whmembs[i_memb]
                ssnaps,tsnaps = snaps_of_member(ense.memlist[memb])
                tsnaps .-= t0
                lineargs = (; color=(memb==whmembs[1] ? :black : :grey79))
                lines!(ax1, tsnaps, scrd.Rs[memb]; lineargs...)
                scatargs = (; color=scrd.perts[memb], colormap=:coolwarm, colorrange=(alpm.pert_scale/2).*(-1,1), marker=(memb==whmembs[1] ? :xcross : :circle), markersize=10)
                scatter!(ax2, tsnaps[argmax(scrd.Rs[memb])], DSs[i_memb,whorl]; alpha=0.5, scatargs...)
                #lines!(ax2, tsnaps, ((sibrank-1)/Nsib).*(1:length(tsnaps)); color=color)
            end
            vlines!.((ax1,ax2), tsnaps1[argmax(scrd.Rs[born_rule(whmembs)])]; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
            hlines!(ax1, scrd.Ss[born_rule(whmembs)]; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
            hlines!(ax2, 0; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
            for (iresp,itresp) in enumerate(tidx_resp)
                DRlims = DRabslim[itresp].*(-1,1)
                vlines!.((ax1,ax2), tsnaps1[itresp]; color=:deepskyblue, linewidth=0.5)
                ax3 = Axis(lout[2+iresp,whorl]; 
                           thmax..., 
                           xlabel="δϕ$(subscr(pert_wavenum))", xlabelvisible=false, xticklabelsvisible=false, 
                           ylabel=@sprintf("δ𝑅(𝑡₀+%.1f)",tsnaps1[itresp]), ylabelrotation=0, ylabelvisible=(whorl==1), yticklabelsvisible=(whorl==1), 
                           limits=((alpm.pert_scale/2).*(-1,1), DRlims)
                          )
                scatter!(ax3, scrd.perts[whmembs], DRs[itresp,:,whorl]; color=scrd.perts[whmembs], colormap=:coolwarm, colorrange=(alpm.pert_scale/2).*(-1,1), marker=:circle) 
                for (i_memb,memb) in enumerate(whmembs)
                    lines!(ax3, scrd.perts[memb].+dphases, DRs[itresp,i_memb,whorl].+scrd.dRs[memb][itresp].*dphases; color=:black, linewidth=0.75)
                end
                hlines!(ax3, 0; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
                vlines!(ax3, 0; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
            end
            ax4 = Axis(lout[2+Ntresp+1,whorl]; 
                       thmax..., 
                       xlabel="δϕ$(subscr(pert_wavenum))", xlabelvisible=true, xticklabelsvisible=true, 
                       ylabel=@sprintf("δS"), ylabelrotation=0, ylabelvisible=(whorl==1), yticklabelsvisible=(whorl==1), 
                       limits=((alpm.pert_scale/2).*(-1,1), DSlims)
                      )
            scatter!(ax4, scrd.perts[whmembs], DSs[:,whorl]; color=scrd.perts[whmembs], colormap=:coolwarm, colorrange=(alpm.pert_scale/2).*(-1,1), marker=:circle) 
            for (i_memb,memb) in enumerate(whmembs)
                lines!(ax4, scrd.perts[memb].+dphases, DSs[i_memb,whorl].+scrd.dSs[memb].*dphases; color=:black, linewidth=0.75)
            end
            hlines!(ax4, 0; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
            vlines!(ax4, 0; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
        end
        for whorl = 1:Nwhorl-1
            colgap!(lout, whorl, 0)
        end
        rowgap!(lout, 1, 0)
        rowgap!(lout, 2, 20)
        for row = 3:(1+Ntresp)
            rowgap!(lout, row, 0)
        end
        rowgap!(lout, 2+Ntresp, 20)

        nrows = 3 + Ntresp
        rowsize!(lout, 1, Relative(1/4))
        rowsize!(lout, 2, Relative(1/6))
        rowsize!(lout, 2+Ntresp+1, Relative(1/6))

        save(joinpath(plotdir,"spaghetti.png"), fig)

        # TODO AD vs reality 

        # ------------------------------------------------------
        
    end
end



