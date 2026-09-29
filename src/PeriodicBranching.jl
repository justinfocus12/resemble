function whorl_of_fdic(fdic::AbstractMemberFDIC, alpm::PeriodicBranchingParams) end

Base.@kwdef struct PeriodicBranchingParams{NFr<:Real} <: AbstractAlgoParams
    sime_root::Int64  # sime for "snapshot time": (physical time) / (snapshot interval)
    Nsnap_trunk::Int64
    Nsnap_branch::Int64
    Nbranch::Ref{Int64} # we might want to extend the number of branches 
    Nwhorl::Ref{Int64} # we might want to extend the number of whorls / trunk segments 
end
function fullsize(alpm::PeriodicBranchingParams)
    return 1 + alpm.Nwhorl[] * alpm.Nbranch[]
end
function slug(alpm::PeriodicBranchingParams)
    s = @sprintf("PeriodicBranching_sroot%d_Nsbr%d", alpm.sime_root, alpm.Nsnap_branch)
    return s
end

struct PeriodicBranchingScorecard{NFr} <: AbstractScorecard{NFr}
    perts::Vector{Vector{NFr}} # scalar perturbations (will also go into forming the FDICs)
    Rs::Vector{Vector{NFr}} # observables of time ("intensity", e.g., Rain); some kind of "reduction" of the full state vector. Each column is a different observable, and each row is a different timestamp.
    Rs_jac::Vector{Matrix{NFr}} # Directional derivatives in the direction of the current perturbation 
    Ss::Vector{NFr} # scalar scores that are computable from (multivariate) R(t)s alone ("severity", e.g., "storm")
    Ss_jac::Vector{Vector{NFr}} # predicted derivatives 

    function PeriodicBranchingScorecard(NFr::Type{<:Real})
        perts = Vector{Vector{NFr}}([])
        Rs = Vector{Vector{NFr}}([])
        Rs_jac = Vector{Matrix{NFr}}([])
        Ss = Vector{NFr}([])
        Ss_jac = Vector{Vector{NFr}}([])
        return new{NFr}(perts, Rs, Rs_jac, Ss, Ss_jac)
    end
end

function initialize_ensemble(fdic_root::AbstractMemberFDIC, alpm::PeriodicBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    ense = Ensemble()
    scrd = PeriodicBranchingScorecard(NFr)
    evolve_algo_state!(ense, scrd, fdic_root, alpm.sime_root, alpm.Nsnap_trunk, nothing, alpm, phpm)
    return ense, scrd
end


function extend_ensemble!(ense::Ensemble, scrd::PeriodicBranchingScorecard{NFr}, alpm::PeriodicBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}, trajdir::String) where NFr<:Real
    Nmemb = enssize(ense)
    @assert Nmemb>0
    parent = which_branch_to_extend(ense, scrd, alpm)
    parentEM = ense.memlist[parent]
    sime_init = parentEM.sime_init + parentEM.Nsnap - 1
    branch = length(Graphs.outneighbors(ense.famtree, parent)) + 1
    #pert = phpm.pert_scale * NFr(van_der_corput(branch+1) - 1//2)
    fdic = build_fdic_from_parent(parentEM.fdic, alpm.Nsnap_branch, Nmemb, branch, alpm, phpm, trajdir)
    evolve_algo_state!(ense, scrd, fdic, sime_init, alpm.Nsnap_branch, parent, alpm, phpm)
end

function evolve_algo_state!(ense::Ensemble, scrd::PeriodicBranchingScorecard{NFr}, fdic::AbstractMemberFDIC, sime_init::Int64, Nsnap::Int64, parent::Ornt{Int64}, alpm::PeriodicBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    # ---------- the main computation happens here ---------
    Rsnaps_jac,Rsnaps,S_jac,S = integrate_and_observe(phpm, fdic) 
    # ------------------------------------------------------
    push!(scrd.perts, fdic.pert)
    push!(scrd.Rs, Rsnaps)
    push!(scrd.Rs_jac, Rsnaps_jac)
    push!(scrd.Ss, S)
    push!(scrd.Ss_jac, S_jac)
    add_member!(ense, EnsembleMember(fdic, sime_init, Nsnap); parent=parent)
end

function build_fdic_from_parent(fdic_anc::AbstractMemberFDIC, Nsnap::Int64, Nmemb::Int64, branch::Int64, alpm::PeriodicBranchingParams{NFr}, phpm::AbstractPhysicsParams{NFr}, trajdir::String) where NFr<:Real
    return error("must implement build_fdic_from_parent")
end

function severity_from_intensity(R::Vector{NFr}) where NFr<:Real
    # if this depends on additional parameters of the specific application, capture those dependencies from the local scope 
    return error("must implement severity function")
end

function which_branch_to_extend(ense::Ensemble, scrd::PeriodicBranchingScorecard{NFr}, alpm::PeriodicBranchingParams{NFr}) where NFr<:Real
    # The particular algorithm can of course override this rule
    born_rule = first
    Nwhorl = num_whorls(ense.famtree; born_rule=born_rule)
    if Nwhorl < alpm.Nwhorl[]
        whorl = Nwhorl + 1 # which whorl to grow from 
    else
        widths = whorl_widths(ense.famtree; born_rule=born_rule)
        whorl = findfirst(<(alpm.Nbranch[]), widths)
    end
    parent = reduce((anc,_)->born_rule(Graphs.outneighbors(ense.famtree, anc)), 1:whorl-1; init=1)
    return parent
end


function assemble_responses(ense::Ensemble, scrd::PeriodicBranchingScorecard{NFr}, alpm::PeriodicBranchingParams{NFr}; born_rule=first) where NFr<:Real
    # subtract the ancestor's response
    Nwhorl = num_whorls(ense.famtree; born_rule)
    Nmemb = enssize(ense)
    DRs = NaN.*ones(NFr, (alpm.Nsnap_branch, alpm.Nbranch[], Nwhorl)) # first column is nans
    DSs = NaN.*ones(NFr, (alpm.Nbranch[], Nwhorl))
    Rs_who = NaN.*ones(NFr,(alpm.Nsnap_branch,1,Nwhorl))
    Ss_who = NaN.*ones(NFr,(1,Nwhorl))
    for whorl = 1:Nwhorl
        whmembs = whorl_members(ense.famtree, whorl; born_rule)
        who = born_rule(whmembs)
        Rs_who[:,1,whorl] .= scrd.Rs[who]
        Ss_who[1,whorl] = scrd.Ss[who]
        for (i_memb,memb) in enumerate(whmembs)
            DRs[:,i_memb,whorl] .= scrd.Rs[memb] .- scrd.Rs[who]
            DSs[i_memb,whorl] = scrd.Ss[memb] - scrd.Ss[who]
        end
    end
    return DRs,Rs_who,DSs,Ss_who
end
# ----------- Post-analysis methods --------------

function estimate_probability(ense::Ensemble, scrd::PeriodicBranchingScorecard{NFr}, alpm::PeriodicBranchingParams{NFr}; born_rule=first) where NFr<:Real
    _,_,DSs,Ss_who = assemble_responses(ense, scrd, alpm; born_rule)
    Ss = DSs .+ Ss_who
    Nwhorl = num_whorls(ense.famtree; born_rule)
    @assert Nwhorl == length(Ss_who)

    levels_who,probs_who = empirical_ccdf(@view(Ss_who[:]))
    levels_bra,probs_bra = empirical_ccdf(@view(Ss[:]))

    prob2rper = (p -> return_period_from_exceedance_probability(p, alpm.Nsnap_branch-1))
    rpers_who = prob2rper.(probs_who)
    rpers_bra = prob2rper.(probs_bra)

    # TODO
    # - customie this function further by weighting different branches depending on the branch number
    # - put into a common histogram
    # - In the EB or TEAMS or DMC versions, compare against DS 

    return (
            levels_who,probs_who,rpers_who,
            levels_bra,probs_bra,rpers_bra
           )
end

function plot_return_curve(ense::Ensemble, scrd::PeriodicBranchingScorecard{NFr}, alpm::PeriodicBranchingParams{NFr}
        ;
        plotdir::String, 
        dtsnap::Rational{Int64}, 
        born_rule=first
    ) where NFr<:Real
    (
     rlevs_who,probs_who,rpers_who,
     rlevs_bra,probs_bra,rpers_bra
    ) = estimate_return_periods(ense, scrd, alpm; born_rule)
    thmax = theme_ax()
    fig = Figure(size=(200,200))
    lout = fig[1,1] = GridLayout()
    ax = Axis(lout[1,1]; thmax..., xlabel="Return period", ylabel="Return level", xscale=log10)
    scatterlines!(ax, rpers_who.*dtsnap, rlevs_who; marker=:circle, markersize=5, color=:black)
    scatterlines!(ax, rpers_bra.*dtsnap, rlevs_bra; marker=:circle, markersize=5, color=:red)
    save(joinpath(plotdir,"return_curves.png"), fig)
end

function plot_nonlinearity(ense::Ensemble, scrd::PeriodicBranchingScorecard{NFr}, alpm::PeriodicBranchingParams{NFr};
        plotdir::String,
        whorl::Int64, 
        born_rule=first,
    ) where NFr<:Real
    # Row 1: spaghetti
    # Row 2: slope of response at 0 AND finite-difference response at 0 
end


function plot_spaghetti(ense::Ensemble, scrd::PeriodicBranchingScorecard{NFr}, alpm::PeriodicBranchingParams{NFr}
        ;
        plotdir::String,
        procdir::String,
        whorl::Int64,
        Ntresp=3, # how many response times to plot 
        pertcoord=1, # which dimension of perturbation to plot 
        born_rule=first,
        label="",
    ) where NFr<:Real
    # TODO
    thmax = theme_ax()
    Nwhorl = num_whorls(ense.famtree)
    # TODO better plotting code 
    dphases = 1/alpm.Nbranch[].* [-1,1]./2
    Rlims = reduce((EE,VV)->(min(EE[1],minimum(VV)),max(EE[2],maximum(VV))), scrd.Rs; init=(Inf,-Inf))
    Slims = extrema(scrd.Ss)
    DRs,Rs_who,DSs,Ss_who = assemble_responses(ense, scrd, alpm; born_rule)
    DRabslim = mapslices(nanmax, abs.(DRs); dims=(2,3))[:,1,1]
    DSabslim = nanmax(abs.(DSs))
    DSlims = DSabslim.*(-1,1)
    whmembs = whorl_members(ense.famtree, whorl)
    ssnaps1 = ssnaps_of_member(ense.memlist[born_rule(whmembs)])
    tsnaps1 = time_from_sime.(Ref(ense), ssnaps1)
    t0 = tsnaps1[1]
    tsnaps1 .-= t0
    perts1d = getindex.(scrd.perts[whmembs], pertcoord)
    pertlims = Resemble.padbounds(perts1d, 0.05)

    figheight = 150+100+75*(Ntresp+1)+100
    fig = Figure(size=(350,figheight))
    lout = fig[1,1] = GridLayout()


    ax1 = Axis(lout[1,1]; thmax..., xlabel=@sprintf("𝑡−%.1f",t0), ylabel="𝑅(𝑡)", title=label, ylabelrotation=0, xlabelvisible=false, xticklabelsvisible=false, limits=((tsnaps1[1],tsnaps1[end]), Rlims))

    ax2 = Axis(lout[2,1]; thmax..., xlabel=@sprintf("𝑡−%.1f",t0), ylabel="δ𝑆=\nδ[maxₜ𝑅(𝑡)]", ylabelrotation=0, xlabelvisible=true, limits=((tsnaps1[1],tsnaps1[end]), DSlims))
    tidx_resp = vcat(
                     argmax(scrd.Rs[born_rule(whmembs)]),
                     range(1, length(tsnaps1); length=Ntresp+2)[2:end-1] .|> round .|> Int64
                    ) |> unique |> sort 
    for i_memb = reverse(1:length(whmembs))
        memb = whmembs[i_memb]
        ssnaps = ssnaps_of_member(ense.memlist[memb])
        tsnaps = time_from_sime.(Ref(ense), ssnaps)
        tsnaps .-= t0
        lineargs = (; color=(memb==whmembs[1] ? :black : :grey79))
        lines!(ax1, tsnaps, scrd.Rs[memb]; lineargs...)
        scatargs = (; color=scrd.perts[memb][pertcoord], colormap=:coolwarm, colorrange=pertlims, marker=(memb==born_rule(whmembs) ? :xcross : :circle), markersize=10)
        scatter!(ax2, tsnaps[argmax(scrd.Rs[memb])], DSs[i_memb,whorl]; alpha=0.5, scatargs...)
        #lines!(ax2, tsnaps, ((sibrank-1)/Nsib).*(1:length(tsnaps)); color=color)
    end
    hlines!(ax1, scrd.Ss[born_rule(whmembs)]; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
    hlines!(ax2, 0; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
    for (iresp,itresp) in enumerate(tidx_resp)
        DRlims = DRabslim[itresp].*(-1,1)
        vlines!.((ax1,ax2), tsnaps1[itresp]; color=:deepskyblue, linewidth=0.5, linestyle=(:dash,:dense))
        ax3 = Axis(lout[2+iresp,1]; 
                   thmax..., 
                   xlabel="δω", xlabelvisible=false, xticklabelsvisible=false, 
                   ylabel=@sprintf("δ𝑅(𝑡₀+%.1f)",tsnaps1[itresp]), ylabelrotation=0, 
                   limits=(pertlims, DRlims)
                  )
        scatter!(ax3, perts1d, DRs[itresp,:,whorl]; color=perts1d, colormap=:coolwarm, colorrange=pertlims, marker=:circle) 
        for (i_memb,memb) in enumerate(whmembs)
            memb != born_rule(whmembs) && lines!(ax3, perts1d[i_memb].+dphases, DRs[itresp,i_memb,whorl].+scrd.Rs_jac[memb][itresp,pertcoord].*dphases; color=:black, linewidth=0.75)
        end
        hlines!(ax3, 0; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
        vlines!(ax3, 0; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
    end
    vlines!.((ax1,ax2), tsnaps1[argmax(scrd.Rs[born_rule(whmembs)])]; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
    ax4 = Axis(lout[2+(Ntresp+1)+1,1]; 
               thmax..., 
               xlabel="δω", xlabelvisible=true, xticklabelsvisible=true, 
               ylabel=@sprintf("δS"), ylabelrotation=0, 
               limits=(pertlims, DSlims)
              )
    scatter!(ax4, perts1d, DSs[:,whorl]; color=perts1d, colormap=:coolwarm, colorrange=pertlims, marker=:circle) 
    for (i_memb,memb) in enumerate(whmembs)
        memb != born_rule(whmembs) && lines!(ax4, perts1d[i_memb].+dphases, DSs[i_memb,whorl].+scrd.Ss_jac[memb][pertcoord].*dphases; color=:black, linewidth=0.75)
    end
    hlines!(ax4, 0; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
    vlines!(ax4, 0; color=:black, linestyle=(:dash,:dense), linewidth=0.5)
    rowgap!(lout, 1, 0)
    rowgap!(lout, 2, 20)
    for row = 3:(1+Ntresp+1)
        rowgap!(lout, row, 0)
    end
    rowgap!(lout, 2+Ntresp+1, 20)

    nrows = 2+(Ntresp+1)+1
    rowsize!(lout, 1, Relative(150/figheight))
    rowsize!(lout, 2, Relative(100/figheight))
    rowsize!(lout, nrows, Relative(100/figheight))

    save(joinpath(plotdir,"spaghetti_response_whorl$(whorl)_pertcoord$(pertcoord).png"), fig)
end
