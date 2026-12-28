include("./TruncatedBurgersHopf.jl")
import Resemble


Base.@kwdef struct TBHBranchingPhysicsParams{NFr<:Real} <: Resemble.AbstractPhysicsParams{NFr}
    tbhpm::TBHParams
    dtsnap::Rational{Int64}
    toffset::Rational{Int64} # the offset, i.e., the value of physical time when sime == 0 
    pert_wavenums::Vector{Int64}
    pert_scale::NFr # maximum angle (as a fraction of 2pi) by which to perturb phases of Fourier modes of the flow field
    qoiname_target::Symbol
end

function terminate(ense::Resemble.Ensemble, scrd::Resemble.BranchingScorecard{NFr}, alpm::Resemble.BranchingParams{NFr}, phpm::TBHBranchingPhysicsParams{NFr}) where NFr<:Real
    return size(ense) >= scrd.Nleaf_limit[]
end

function pert_rank(phpm::TBHBranchingPhysicsParams)
    return length(phpm.pert_wavenums)
end

function slug(phpm::TBHBranchingPhysicsParams{NFr}) where NFr<:Real
    s = join([
              "pwn"*join(string.(phpm.pert_wavenums), "-"),
              @sprintf("psc%.1E", phpm.pert_scale),
             ], "_") |> Resemble.dot2p
    return s
end

function label(phpm::TBHBranchingPhysicsParams{NFr}) where NFr<:Real
    s1 = label(phpm.tbhpm)
    s2 = @sprintf("ω ∈ {%s}", join(["ϕ$(Resemble.subscr(k))" for k=phpm.pert_wavenums], ","))
    s = s1*", "*s2
    return s
end

Base.@kwdef struct TBHBranchingFDIC{NFr<:Real} <: Resemble.AbstractMemberFDIC 
    # initial conditions, duration
    sime_init::Int64
    duration::Int64
    init_cond_filepath::String
    simdir::Union{Nothing,String}
    traj_filepath::Union{Nothing,String} # trajectory (maybe reduced version) 
    term_cond_filepath::Union{Nothing,String} # Restart file 
    # forcing
    perts::NTuple{Npert,Vector{NFr}} where Npert
    simes_pert::NTuple{Npert,Int64} where Npert
end
function check(fdic::TBHBranchingFDIC{NFr}) where NFr<:Real
    @assert fdic.sime_init <= minimum(fdic.simes_pert) <= maximum(fdic.simes_pert) 
    return fdic
end
function specify_fdic_filepaths(fdic::TBHBranchingFDIC{NFr}, simdir::String, traj_filepath::String, term_cond_filepath::String) where NFr<:Real
    return TBHBranchingFDIC{NFr}(; (fn=>getfield(fdic,fn) for fn=[:sime_init,:duration,:init_cond_filepath,:perts,:simes_pert])..., simdir, traj_filepath, term_cond_filepath)
end

# --------- Convenience -----------
vtor(numden::Vector{Int64}) = numden[1]//numden[2]
tofs(sime::Real, phpm::TBHBranchingPhysicsParams) = phpm.toffset + sime * phpm.dtsnap
soft(timestamp::Real, phpm::TBHBranchingPhysicsParams) = round(Int64, (timestamp-phpm.toffset)/phpm.dtsnap)
dtofds(dsime::Real, phpm::TBHBranchingPhysicsParams) = dsime * phpm.dtsnap
dsofdt(dtimestamp::Real, phpm::TBHBranchingPhysicsParams) = round(Int64, dtimestamp/phpm.dtsnap)

# ----------- Getters ---------------
Resemble.get_sime_init(fdic::TBHBranchingFDIC{NFr}) where NFr<:Real = fdic.sime_init
Resemble.get_sime_split(fdic::TBHBranchingFDIC{NFr}) where NFr<:Real = fdic.simes_pert[end]
Resemble.get_pert_split(fdic::TBHBranchingFDIC{NFr}) where NFr<:Real = fdic.perts[end]
Resemble.get_duration(fdic::TBHBranchingFDIC{NFr}) where NFr<:Real = fdic.duration

# TODO getter functions for subsets of the quantities of interest: those to differentiate and those not to differentiate 
function categorize_qoinames(qoinames::NTuple{Nqoi,Symbol}) where Nqoi
    filtbysuffix(suffix) = filter(sym->endswith(String(sym),suffix), qoinames)
    qoinames_oft_jac = filtbysuffix("_jac")
    qoinames_peak = filtbysuffix("_peak")
    qoinames_speak = filtbysuffix("_speak")
    qoinames_oft = tuple(setdiff(qoinames, (qoinames_oft_jac...,qoinames_peak...,qoinames_speak...))...)
    return qoinames_oft,qoinames_oft_jac,qoinames_peak,qoinames_speak 
end


function Resemble.integrate_and_observe(phpm::TBHBranchingPhysicsParams{NFr}, fdic::TBHBranchingFDIC{NFr}, alpm::Resemble.BranchingParams{NFr}) where NFr<:Real
    tbhpm = phpm.tbhpm
    uok_init,umom_init = jldopen(fdic.init_cond_filepath,"r") do f
        return f["uok"],f["umom"]
    end
    umom_init_const = tuple(umom_init...)
    tsnaps = phpm.toffset .+ phpm.dtsnap.*(Resemble.get_sime_init(fdic) .+ collect(0:Resemble.get_duration(fdic)))
    Nstep_persnap = ceil(Int64, phpm.dtsnap/tbhpm.dtstep)
    @infiltrate Resemble.get_duration(fdic) <= 0
    uoksnaps = zeros(Complex{NFr}, (tbhpm.Kx+1,Resemble.get_duration(fdic)+1))
    umomsnaps = zeros(NFr, (3,Resemble.get_duration(fdic)+1))
    umom_term = zeros(NFr, 3)
    uok_term = zeros(Complex{NFr}, tbhpm.Kx+1)
    t_init_real = NFr(tofs(Resemble.get_sime_init(fdic),phpm))
    # TODO modify into a sequence of perturbation times 
    ts_pert_real = NFr.(tofs.(fdic.simes_pert, Ref(phpm))) #Resemble.get_sime_pert(fdic))
    dtstep_real = NFr(tbhpm.dtstep) 
    function pertfun_generic!(sim,pert_generic)
        for i_pert_sime = 1:length(fdic.simes_pert)
            if abs(sim.t[] - ts_pert_real[i_pert_sime]) < phpm.dtsnap/2
                perturb!(sim.uokpad, pert_generic[i_pert_sime], phpm.pert_wavenums, phpm.pert_scale)
            end
        end
    end
    qoinames_oft,qoinames_oft_jac,qoinames_peak,qoinames_speak = categorize_qoinames(alpm.qoinames)
    function qois_ofpert(pert_generic)
        qois_oft,sim = integrate_and_observe!(uoksnaps, umomsnaps, uok_term, umom_term, uok_init, [umom_init_const...], t_init_real, Nstep_persnap, 0, tbhpm, qoisfun_standard, pertfun_generic!, pert_generic)
        #uok_term[:] .= getuok(sim) #TODO THIS LINE IS THE CULPRIT ??? 
        return qois_oft
    end
    dperts = tuple((deepcopy(fdic.perts) for _=1:pert_rank(phpm))...)
    k = 0
    for pertc = 1:pert_rank(phpm)
        k += 1
        dperts[k][end][pertc] = 1.0
    end
    qois_oft = qois_ofpert(fdic.perts)
    qois = Dict{Symbol,Array{NFr}}()
    # Calculate values and timings of the peaks 
    for (i_qoiname,qoiname) in enumerate(qoinames_standard())
        qois[qoiname] = qois_oft[i_qoiname,:]
        peakval,ispeak = findmax(qois[qoiname])
        qois[qoiname*"_peak"] = [peakval]
        qois[qoiname*"_speak"] = [NFr(Resemble.get_sime_init(fdic) + ispeak - 1)]
    end

    

    
    # ---------- save the simulation --------------
    mkpath(dirname(fdic.traj_filepath))
    jldopen(fdic.traj_filepath, "w") do f
        f["uoksnaps"] = uoksnaps
        f["umomsnaps"] = umomsnaps

        f["tsnaps"] = tsnaps
    end
    # ---------- save the end state --------------
    mkpath(dirname(fdic.term_cond_filepath))
    jldopen(fdic.term_cond_filepath, "w") do f
        f["uok"] = uok_term #uoksnaps[:,end]
        f["t"] = tsnaps[end]
        f["umom"] = umom_term
    end
    #R = spec2gridpoint(usnaps, NFr(pi))
    return qois 
end
function energy_density_midchannel(u::Vector{Complex{NFr}}) where {NFr<:Real}
    return spec2gridpoint(u,NFr(pi))^2/2
end
function peak_restricting_drift(qoi::Vector{NFr}, sime_init::Int64, sime_peak_parent::Int64, sime_peak_max_drift::Int64) where NFr<:Real 
    sime_min,sime_max = sime_peak_parent .+ (-1,1).*sime_peak_max_drift
    i_snap_min,i_snap_max = clamp.((sime_peak_parent-sime_init+1) .+ (-1,1).*sime_peak_max_drift, 1, length(qoi))
    i_sime_peak = i_snap_min - 1 + argmax(qoi[i_snap_min:i_snap_max])
    return qoi[i_sime_peak], sime_init+i_sime_peak-1
end


function perturb!(uok::Vector{Complex{NFr}}, pert::Vector{NFr}, pert_wavenums::Vector{Int64}, pert_scale::NFr) where NFr<:Real
    for (i,k) in enumerate(pert_wavenums)
        uok[1+k] *= exp(1im*2pi*pert_scale*pert[i])
        # Make sure the fractional change is what we want 
    end
end

function perturb(uok::Vector{Complex{NFr}}, pert::Vector{NFr}, pert_wavenums::Vector{Int64}, pert_scale::NFr) where NFr<:Real
    uoknew = deepcopy(uok)
    perturb!(uoknew, pert, pert_wavenums, pert_scale)
    return uoknew
end

function Resemble.build_fdic(ense::Resemble.Ensemble, scrd::Resemble.BranchingScorecard{NFr}, alpm::Resemble.BranchingParams{NFr}, phpm::TBHBranchingPhysicsParams{NFr}, parentmemb::Int64, sime_split::Int64, sime_term::Int64, global_address::Int64, fdic_parent::TBHBranchingFDIC) where NFr<:Real
    #fdic_parent = ense.memblist[parentmemb].fdic
    # Build the next perturbation 
    share_restart = (sime_split < Resemble.get_sime_term(fdic_parent))
    num_perts_inherited,sime_init = (
                                     share_restart ? 
                                     (sum(<=(sime_split), fdic_parent.simes_pert),Resemble.get_sime_init(fdic_parent)) : 
                                     (0,Resemble.get_sime_term(fdic_parent))
                                    )
    simes_pert = (fdic_parent.simes_pert[1:num_perts_inherited]..., sime_split)
    siblings = Resemble.get_membs_by_whorl(parentmemb, sime_split, ense, scrd)
    whorl_size = length(siblings)
    pert_split = Resemble.lattice_rule_seq(NFr, whorl_size+2, pert_rank(phpm))[:,end]
    perts = (fdic_parent.perts[1:num_perts_inherited]..., pert_split)

    duration = sime_term - sime_init
    if duration<0; error(); end
    # file information 
    init_cond_filepath = share_restart ? fdic_parent.init_cond_filepath : fdic_parent.term_cond_filepath
    simdir = fdic_parent.simdir
    trajdir = joinpath(simdir, "traj")
    traj_filepath, term_cond_filepath = Resemble.mapnt(
                                                       fp->fp.*string(global_address), 
                                                       filepaths_traj_term(phpm, global_address, trajdir)
                                                      )
    fdic = TBHBranchingFDIC(; perts, simes_pert, duration, sime_init, simdir, init_cond_filepath, traj_filepath, term_cond_filepath)
    return fdic #(; parentmemb,fdic)
end

function plot_error_growth(ense::Resemble.Ensemble, scrd::Resemble.BranchingScorecard, phpm::TBHBranchingPhysicsParams{NFr}, alpm::Resemble.BranchingParams{NFr}, 
        ;
        distfun=nothing,
        plotdir::String,
        procdir::String,
        whorl::Int64,
        born_rule=first,
        pert_wavenums::Vector{Int64},
        minpertmag=nothing,
    ) where NFr<:Real
    # TODO 
    tbhpm = phpm.tbhpm
    whmembs = Resemble.whorl_members(ense.famtree, whorl; born_rule)
    Nmemb = length(whmembs)
    ssnaps = Resemble.ssnaps_of_member(ense.memblist[whmembs[1]])
    Nsnap = length(ssnaps)
    tsnaps = Resemble.time_from_sime.(Ref(ense), ssnaps)
    t0 = tsnaps[1]
    tsnaps .-= t0
    uoksnaps = zeros(Complex{NFr}, (Nmemb, tbhpm.Kx+1, Nsnap))
    imemb0 = findfirst(==(born_rule(whmembs)), whmembs)
    for (i_memb,memb) in enumerate(whmembs)
        jldopen(ense.memblist[memb].fdic.traj_filepath, "r") do f
            uoksnaps[i_memb,:,:] .= f["uoksnaps"]
        end
    end
    ensmean = mean(uoksnaps; dims=1)
    dspecmean_from_nopert = abs2.(mean((uoksnaps .- uoksnaps[imemb0:imemb0,:,:]); dims=1)[1,:,:])
    dspecmean_from_ensmean = mean(abs2.(uoksnaps .- ensmean); dims=1)[1,:,:]


    dists_from_nopert = zeros((Nmemb,Nsnap))
    dists_from_ensmean = zeros((Nmemb,Nsnap))
    if isnothing(distfun)
        distfun = (u,v) -> energy(u .- v) # DKE
    end
    for i_memb = 1:Nmemb
        for isnap = 1:Nsnap
            dists_from_nopert[i_memb,isnap] = distfun(@view(uoksnaps[i_memb,:,isnap]), @view(uoksnaps[imemb0,:,isnap]))
            dists_from_ensmean[i_memb,isnap] = distfun(@view(uoksnaps[i_memb,:,isnap]), @view(ensmean[1,:,isnap]))
        end
    end

    jldopen(joinpath(procdir,"errgrowth.jld2"), "w") do f
        f["dists_from_nopert"] = dists_from_nopert
        f["dists_from_ensmean"] = dists_from_ensmean
    end


    if isnothing(minpertmag); minpertmag = reduce(min, (D->minimum(filter(>(0),D))).((dists_from_nopert, dists_from_ensmean))); end

    thmax = theme_ax()
    fig = Figure(size=(300,500))
    lout = fig[1,1] = GridLayout()
    distmax = 3*reduce(max, maximum.((dists_from_nopert,dists_from_ensmean)))
    axlims = ((tsnaps[1],tsnaps[end]), (minpertmag, distmax))
    ax1 = Axis(lout[1,1]; thmax..., xlabel=@sprintf("𝑡-%.1f", t0), ylabel="(½)‖δ𝑢‖²", title=label(phpm), xlabelvisible=false, xticklabelsvisible=false, limits=axlims, yscale=log10)
    for i_memb = 1:Nmemb
        lines!(ax1, tsnaps, dists_from_nopert[i_memb,:]; color=:grey79)
    end
    lines!(ax1, tsnaps, dists_from_nopert[imemb0,:]; color=:black)

    ax3 = Axis(lout[2,1]; thmax..., xlabel=@sprintf("𝑡-%.1f", t0), ylabel="𝑘")
    hm3 = heatmap!(ax3, tsnaps, collect(0:tbhpm.Kx), dspecmean_from_nopert'; colormap=:amp) 
    hlines!(ax3, pert_wavenums; color=:black, linestyle=(:dash,:dense), linewidth=0.5)

    linkxaxes!(ax1, ax3, )
    rowgap!(lout, 1, 0)
    save(joinpath(plotdir,"errgrowth_whorl$(whorl).png"), fig)


end

function get_simdir(exptdir::String, phpm::TBHBranchingPhysicsParams, alpm::Resemble.BranchingParams)
    simdir = joinpath(exptdir, slug(phpm.tbhpm), slug(phpm), Resemble.slug(alpm))
    return simdir
end
function filepaths_traj_term(phpm::TBHBranchingPhysicsParams, memb::Int64, trajdir::String)
    # TODO outsourcethis file-naming function to a utility file shared by only TBH components 
    traj_filepath = joinpath(trajdir,@sprintf("memb%d",memb),"traj.jld2")
    term_cond_filepath = joinpath(trajdir,@sprintf("memb%d",memb),"term_cond.jld2")
    return (; traj_filepath,term_cond_filepath)
end

function find_initial_conditions_from_DS(
        DS_simdir::String, 
        horizon_prepeak_phys::Rational{Int64}, 
        horizon_postpeak_phys::Rational{Int64}, 
        mingap_phys::Rational{Int64}, 
        dsofdt::Function,
        qoifuns::NamedTuple, # functions of the state directly
        qoiname_target::Symbol,
        qoifun_target::Function,
        qoicquant_target::NFr,
    ) where {NFr<:Real}
    # ---- find an event from a DS --------
    DS_traj_filepath(i_memb_DS) = joinpath(DS_simdir,"traj","memb$(i_memb_DS)","traj.jld2")
    Nmemb_DS = sum(isfile.(DS_traj_filepath.(1:180)))
    @show Nmemb_DS
    qoinames = keys(qoifuns)
    compute_qoisnaps_DS_memb(i_memb_DS) = jldopen(DS_traj_filepath(i_memb_DS), "r") do ff
        qoisnaps_DS_memb = (; 
                            (qoiname=>trajectorize(qoifuns[qoiname])(ff["uoksnaps"])
                             for qoiname=qoinames)...
                           )
        return qoisnaps_DS_memb
    end
    load_tsnaps_DS_memb(i_memb_DS) = jldopen(DS_traj_filepath(i_memb_DS),"r") do f
        return f["tsnaps"]
    end
    load_uoksnaps_umomsnaps_DS_memb(i_memb_DS) = jldopen(DS_traj_filepath(i_memb_DS),"r") do f
        return (; uoksnaps=f["uoksnaps"], umomsnaps=f["umomsnaps"])
    end
    uok1,umom1 = load_uoksnaps_umomsnaps_DS_memb(1);

    tsnaps_chunks_DS = map(load_tsnaps_DS_memb, 1:Nmemb_DS)
    tsnap_starts_DS = first.(tsnaps_chunks_DS)
    tsnap_stops_DS = last.(tsnaps_chunks_DS)
    tsnaps_DS = reduce(Resemble.vcatclip, tsnaps_chunks_DS)
    println("got tsnaps_DS, about to compute qoisnaps")
    qoisnaps_DS_chunks = map(compute_qoisnaps_DS_memb, 1:Nmemb_DS)
    println("got qoisnaps_DS_chunks")
    qoisnaps_DS = (; (qoiname=>reduce(Resemble.catclip,getfield.(qoisnaps_DS_chunks,qoiname)) for qoiname=qoinames)...)
    println("catclipped")
    qoitarget_snaps = qoifun_target(qoisnaps_DS)
    itmin = searchsortedfirst(tsnaps_DS, horizon_prepeak_phys)
    sniptime(arr) = (timedim = ndims(arr); Nt = size(arr,timedim); selectdim(arr, timedim, itmin+1:Nt))
    (
     qoitarget_snaps,
     tsnaps_DS,
    ) = map(sniptime, 
            (qoitarget_snaps,
             tsnaps_DS,
            )
           )
    qoisnaps_DS = Resemble.mapnt(sniptime, qoisnaps_DS)
    println("snipped times")
    threshold = NFr(quantile(qoitarget_snaps, 1-qoicquant_target))

    # finding multiple
    qoispeak,isnaps_peak = Resemble.find_peaks_over_threshold(qoitarget_snaps[(1+dsofdt(horizon_prepeak_phys)):end-dsofdt(horizon_postpeak_phys)-1], threshold, dsofdt(mingap_phys), dsofdt(mingap_phys))
    @infiltrate any(diff(isnaps_peak) .< dsofdt(mingap_phys))
    isnaps_peak .+= dsofdt(horizon_prepeak_phys)
    returnperiod_base = NFr(mean(diff(isnaps_peak)))
    threshold = (1//2 .+ [1,-1].*11//20)'*[minimum(qoispeak),maximum(qoispeak)]
    Npeak = length(isnaps_peak)
    # Load full-state observables only as needed from the full dataset 
    function load_uoksnap_umomsnap(tsnap::Rational{Int64})
        iseg = searchsortedlast(tsnap_starts_DS, tsnap)
        uokmom = load_uoksnaps_umomsnaps_DS_memb(iseg)
        isnap = dsofdt(tsnap-tsnap_starts_DS[iseg])+1 
        uoksnap = uokmom.uoksnaps[:,isnap]
        umomsnap = uokmom.umomsnaps[:,isnap]
        return uoksnap,umomsnap
    end
    println("about to zip & loop through")
    function get_peak_context(isnap_peak) 
        time_target = tsnaps_DS[isnap_peak]
        time_root = time_target - horizon_prepeak_phys
        isnap_root = searchsortedlast(tsnaps_DS,time_root)
        uok_root,umom_root = load_uoksnap_umomsnap(time_root)
        qoitarget_segment = qoitarget_snaps[isnap_peak-dsofdt(horizon_prepeak_phys):isnap_peak+dsofdt(horizon_postpeak_phys)]
        qoisnaps_segment = (; (qoiname=>qoisnaps_DS[qoiname][isnap_peak-dsofdt(horizon_prepeak_phys):isnap_peak+dsofdt(horizon_postpeak_phys)]  for qoiname=qoinames)...)
        return (; time_target,time_root,uok_root,umom_root,qoitarget_segment,qoisnaps_segment,)
    end
    times_target = zeros(Rational{Int64}, Npeak)
    times_root = zeros(Rational{Int64}, Npeak)
    Nk = size(uok1,1);
    Nmom = size(umom1,1);
    uoks_root = tuple((zeros(Complex{NFr},Nk) for _=1:Npeak)...)
    umoms_root = tuple((zeros(NFr,Nmom) for _=1:Npeak)...)
    qoitarget_segments = ntuple(_->zeros(NFr, 1+dsofdt(horizon_prepeak_phys+horizon_postpeak_phys)), Npeak)
    qoisnaps_segments = ntuple(_->(; (qoiname=>zeros(NFr, 1+dsofdt(horizon_prepeak_phys+horizon_postpeak_phys)) for qoiname=qoinames)...), Npeak)
    for (i_peak,isnap_peak) in enumerate(isnaps_peak)
        peak_context = get_peak_context(isnap_peak)
        times_target[i_peak] = peak_context.time_target
        times_root[i_peak] = peak_context.time_root
        uoks_root[i_peak] .= peak_context.uok_root
        umoms_root[i_peak] .= peak_context.umom_root
        qoitarget_segments[i_peak] .= peak_context.qoitarget_segment
        for qoiname=qoinames
            qoisnaps_segments[i_peak][qoiname] .= peak_context.qoisnaps_segment[qoiname]
        end
        println("contextualizd peak $(i_peak) out of $(length(isnaps_peak))")
    end

    return (; 
            qoisnaps_DS,
            times_target,
            times_root,
            uoks_root,
            umoms_root, 
            returnlevel_base=threshold, 
            returnperiod_base, 
            qoitarget_max=maximum(qoispeak), 
            qoitarget_peaks=qoispeak, 
            qoitarget_segments, 
            qoisnaps_segments
           )
end

"""
Make pairs (fdic,scrd) by extracting initial conditions from long DS. Leave directories for terminal conditions and trajectories unspecified. 
"""
function initialize_fdics_scrds(
        alpm::Resemble.BranchingParams{NFr}, 
        phpm::TBHBranchingPhysicsParams{NFr}, 
        horizon_prepeak_phys::Rational{Int64},
        horizon_postpeak_phys::Rational{Int64},
        mingap_phys::Rational{Int64},
        DS_simdir::String, # where to look for the Direct Simulation output 
        initdir::String, 
        qoifuns::NamedTuple,
        qoifun_target::Function,
        qoiname_target::Symbol,
        qoicquant_target::NFr,
        Nleaf_limit::Int64,
    ) where {NFr<:Real}
    DS_procdir = joinpath(DS_simdir,"processed")
    (;
     qoisnaps_DS,
     times_target,
     times_root,
     uoks_root,
     umoms_root,
     returnlevel_base,
     returnperiod_base,
     qoitarget_max,
     qoitarget_peaks,
     qoitarget_segments,
     qoisnaps_segments
    ) = find_initial_conditions_from_DS(
                                       DS_simdir,
                                       horizon_prepeak_phys,
                                       horizon_postpeak_phys,
                                       mingap_phys,
                                       (dt->dsofdt(dt,phpm)),
                                       qoifuns,
                                       qoiname_target,
                                       qoifun_target,
                                       qoicquant_target,
                                      )
    Ninit = length(times_target)
    fdics_root = Vector{TBHBranchingFDIC}([])
    scrds_init = Vector{Resemble.BranchingScorecard{NFr}}([])
    function build_next_fdic_scorecard(i_root,time_target,time_root,uok_root,umom_root)
        sime_target,sime_root = soft.((time_target,time_root), Ref(phpm))
        sime_root = sime_target - dsofdt(horizon_prepeak_phys, phpm)

        init_cond_filepath = joinpath(initdir,"root$(i_root).jld2")
        jldopen(init_cond_filepath,"w") do ff
            ff["uok"] = uok_root
            ff["t"] = time_root #tofs(sime_root, phpm)
            ff["umom"] = umom_root
        end
        scrd_init = Resemble.BranchingScorecard(alpm; sime_root)
        scrd_init.Nleaf_limit[] = Nleaf_limit
        fdic_root = TBHBranchingFDIC{NFr}(; 
                                         sime_init=scrd_init.sime_root,
                                         duration=dsofdt(horizon_prepeak_phys+horizon_postpeak_phys, phpm), 
                                         init_cond_filepath, 
                                         simdir=nothing,
                                         traj_filepath=nothing,
                                         term_cond_filepath=nothing,
                                         perts=(zeros(NFr, pert_rank(phpm)), ),
                                         simes_pert=(scrd_init.sime_root, ),
                                        ) 
        return scrd_init,fdic_root
    end
    for i_root = 1:Ninit
        println("Starting to build fdic $(i_root) out of $(length(times_target))")
        scrd_init,fdic_root = build_next_fdic_scorecard(i_root,getindex.((times_target,times_root,uoks_root,umoms_root), i_root)...)
        push!(fdics_root,fdic_root)
        push!(scrds_init,scrd_init)
    end
    return (; fdics_root,scrds_init,returnlevel_base,returnperiod_base,qoitarget_peaks,qoitarget_max,qoitarget_segments,qoisnaps_segments)
end



function run_Branching_TBH(config::Dict, nextsplitrule::Resemble.AbstractNextSplitRule)
    todo = Dict{String,Bool}(
                             "overwrite" =>                     1,
                             "run" =>                           1,
                             "plot_hovmoller" =>                1,
                             "plot_spaghetti" =>                1,
                             "plot_stats" =>                    1,
                            )
    # ===================
    #     constants 
    #     ---------
    NFr = getfield(Base, Symbol(config["NFr"]))
    tbhpm = TBHParams{NFr}(; Kx=config["Kx"], consmom=tuple(config["consmom"]...), dtstep=vtor(config["dtstep_numden"]))
    phpm = TBHBranchingPhysicsParams{NFr}(;
                                         tbhpm, 
                                         dtsnap = vtor(config["dtsnap_numden"]),
                                         toffset = vtor(config["toffset_numden"]),
                                         pert_wavenums = config["pert_wavenums"],
                                         pert_scale = config["pert_scale"],
                                         qoiname_target = Symbol(config["qoiname_target"]),
                                        )

    # =============================================================
    #     Define the algorithmic parameters 
    alpm = Resemble.BranchingParams{NFr}(; nextsplitrule, qoinames=tuple(Symbol.(config["qoinames"])...))
    exptdir = config["exptdir"]
    simdir = get_simdir(exptdir, phpm, alpm) 
    initdir = joinpath(simdir,"init") 
    trajdir = joinpath(simdir,"traj")
    procdir = joinpath(simdir,"processed")
    plotdir = joinpath(simdir,"plot")
    for dir = [initdir,trajdir,procdir,plotdir]; mkpath(dir); end

    DS_simdir = joinpath(config["DS_simdir_presuf"][1], slug(tbhpm), config["DS_simdir_presuf"][2])

    if todo["run"]
        mkpath(simdir)
        open(joinpath(simdir,"config.toml"), "w") do f
            TOML.print(f,config)
        end
        if (!todo["overwrite"]) && isfile(joinpath(simdir, "ensemble.jld2")) && isfile(joinpath(simdir,"scorecard.jld2"))
            ense,scrd = Resemble.load_algo_state(simdir)
            scrd.Nleaf_limit[] = config["Nleaf_limit"]
        else
            mkpath(trajdir)
            #     Define the initial conditions
            qoifuns = qoifuns_standard(NFr)
            qoifun_target = qoisnaps->qoisnaps[phpm.qoiname_target]
            (; 
             fdics_root, 
             scrds_init
            ) = initialize_fdics_scrds(
                                       alpm,
                                       phpm,
                                       vtor(config["horizon_prepeak_phys_numden"]),
                                       vtor(config["horizon_postpeak_phys_numden"]),
                                       vtor(config["mingap_phys_numden"]),
                                       DS_simdir,
                                       initdir,
                                       qoifuns,
                                       qoifun_target,
                                       phpm.qoiname_target,
                                       NFr(config["qoicquant_target"]),
                                       config["Nleaf_limit"],
                                      )
            scrd_init = scrds_init[1]
            memb = 1
            traj_filepath = joinpath(trajdir,@sprintf("memb%d",memb),"traj.jld2")
            term_cond_filepath = joinpath(trajdir,@sprintf("memb%d",memb),"term_cond.jld2")
            fdic_root = specify_fdic_filepaths(fdics_root[1], simdir, traj_filepath, term_cond_filepath)
            ense,scrd = Resemble.initialize_ensemble(scrd_init, fdic_root, alpm, phpm)
            Resemble.save_algo_state(ense, scrd, simdir)
        end

        while !terminate(ense, scrd, alpm, phpm)
            println("---------- PROGRESS $(Resemble.size(ense)/scrd.Nleaf_limit[]) grown ------------")
            Resemble.extend_ensemble!(ense, scrd, alpm, phpm)
            Resemble.save_algo_state(ense, scrd, simdir)
        end
    end
    # =======================================================
    #                Postprocessing and visualization 
    # =======================================================
    ense,scrd = Resemble.load_algo_state(simdir)
    if todo["plot_larva"]
        qoinames_oft,qoinames_oft_jac,qoinames_peak,qoinames_speak = categorize_qoinames(alpm.qoinames)
        for qoiname = qoinames_oft
            qoiname_peak = Symbol(String(qoiname)*"_peak")
            qoiname_speak = Symbol(String(qoiname)*"_speak")
            qoiname_jac= Symbol(String(qoiname)*"_jac")
            Nast = length(scrd.asts)
            whorls = sortperm(scrd.asts)
            thmax = theme_ax()
            for pertcoord = 1:pert_rank(phpm)
                fig = Figure(size=(400,100*Nast))
                lout = fig[1,1] = GridLayout()
                axs_rsp = map(i->Axis(lout[i,1]; thmax...,
                                      limits=((-1,1)./2, tuple(extrema(getindex.(scrd.qois[qoiname_peak],1))...)),
                                      xlabel=@sprintf("δω/(2π⋅%.2f)",phpm.pert_scale), xlabelvisible=(i==Nast), xticklabelsvisible=(i==Nast),
                                      ylabel=@sprintf("𝐴=\n%.2f", dtofds(scrd.asts[whorls[i]], phpm)), ylabelrotation=0,
                                      title=label(phpm)*"\n"*qoislabel_standard(qoiname), titlevisible=(i==1),
                                     ), 1:Nast) |> collect
                memb_trunk = 1
                fdic_trunk = ense.memblist[memb_trunk].fdic
                qoi_peak_trunk = scrd.qois[qoiname_peak][memb_trunk][1]
                ispeak_trunk = Int64(scrd.qois[qoiname_speak][memb_trunk][1] - Resemble.get_sime_init(fdic_trunk) + 1)
                for i = 1:Nast
                    membs = Resemble.get_membs_by_whorl(whorls[i], scrd)
                    ax = axs_rsp[i]
                    for memb = membs
                        fdic = ense.memblist[memb].fdic
                        ispeak = Int64(scrd.qois[qoiname_speak][memb][1] - Resemble.get_sime_init(fdic) + 1)
                        pertc = Resemble.get_pert_split(fdic)[pertcoord]
                        scatter!(ax, pertc, scrd.qois[qoiname][memb][ispeak]; color=:firebrick)
                        lines!(ax, pertc.+[-1,1]./20, scrd.qois[qoiname_peak][memb][].+scrd.qois[qoiname_jac][memb][ispeak,pertcoord].*[-1,1]./20; color=:firebrick)
                    end
                    hlines!(ax, qoi_peak_trunk; color=:black, linestyle=(:dash,:dense))
                end
                for i=1:Nast-1; rowgap!(lout, i, 0); end
                save(joinpath(plotdir,"larva_$(qoiname)_pertcoord$(pertcoord).png"), fig)
            end
        end
    end

    if todo["plot_hovmoller"]
        # TODO migrate this to a function 
        Nmemb = Resemble.size(ense)
        thmax = theme_ax()
        Nhov = 3
        fig = Figure(size=(500,100*Nhov))
        lout = fig[1,1] = GridLayout()
        axs_hov = map(i->Axis(lout[i,1]; thmax...,
                              limits=(scrd.sime_root .+ (0,Resemble.get_duration(ense.memblist[1].fdic)),(0,2pi)),
                              yticks=([0,pi,2pi],["0","π","2π"]),
                              xlabel="𝑡", title=label(phpm),
                               titlevisible=(i==1),
                             ), 
                      1:Nhov) |> collect
        qoiname = :urm
        axs_qoi = map(i->Axis(lout[i,2]; thmax...,
                              xlabel="𝑡", title=qoislabel_standard(qoiname, label_field=true),
                              xlabelvisible=(i==Nhov),xticklabelsvisible=(i==Nhov), titlevisible=(i==1),
                             ), 1:Nhov) |> collect
        Nx = 256
        xgrid = collect(range(0, 2*pi; length=Nx+1)[1:Nx])
        uoksnaps_trunk,uoxsnaps_trunk,tsnaps_trunk = jldopen(ense.memblist[1].fdic.traj_filepath,"r") do ff; return ff["uoksnaps"],spec2grid(ff["uoksnaps"],Nx),ff["tsnaps"]; end
        qoi_trunk = scrd.qois[qoiname][1]
        for i = 1:Nast
            membs = Resemble.get_membs_by_whorl(whorls[i],scrd)
            memb_neartop = membs[1+argmax(scrd.qois[Symbol(String(qoiname)*"_peak")][membs[2:end]])]
            fdic_top = ense.memblist[memb_neartop].fdic
            ax = axs_hov[i]
            @show Resemble.get_pert_split(fdic_top)
            uoksnaps,uoxsnaps,tsnaps = jldopen(fdic_top.traj_filepath,"r") do ff; return ff["uoksnaps"],spec2grid(ff["uoksnaps"],Nx),ff["tsnaps"]; end
            hm = heatmap!(ax, tsnaps, xgrid, uoxsnaps'; colormap=:coolwarm, colorrange=(-1,1).*maximum(abs.(uoxsnaps_trunk)))
            co = contour!(ax, tsnaps, xgrid, uoxsnaps_trunk'; color=:black, linewidth=0.25, levels=collect(range(((-1,1).*maximum(abs.(uoxsnaps_trunk)))...; length=3)))
            hlines!(ax, 2pi.*[1/3,2/3]; color=:black, linestyle=(:dash,:dense))
            ax = axs_qoi[i]
            for memb = membs
                lines!(ax, tsnaps, scrd.qois[qoiname][memb]; color=:grey79)
            end
            lines!(ax, tsnaps, scrd.qois[qoiname][memb_neartop]; color=:red)
            lines!(ax, tsnaps, scrd.qois[qoiname][1]; color=:black, linestyle=(:dash,:dense))
            for ax = [axs_hov[i],axs_qoi[i]]
                vlines!(ax, tofs(scrd.sime_target, phpm); color=:black, linestyle=:solid, linewidth=0.5)
                vlines!(ax, tofs(Resemble.get_sime_split(fdic_top), phpm); color=:black, linestyle=:solid, linewidth=0.5)
            end
        end
        for i = 1:Nast-1
            rowgap!(lout, i, 0)
        end
        colgap!(lout, 1, 10)
        linkyaxes!(axs_qoi...)
        linkxaxes!(axs_qoi...,axs_hov...)
        save(joinpath(plotdir,"hovs.png"),fig)


        # ------------------------------------------------------
        
    end
    if todo["plot_spaghetti"]
        # TODO migrate this to a function
        ense,scrd = Resemble.load_algo_state(simdir)
        Nmemb = size(ense)
        tsnapss = collect(map(memb->tofs.(Resemble.load_sime(memb, ense), Ref(phpm)), 1:Nmemb))
        qoinames_oft,qoinames_oft_jac,qoinames_peak,qoinames_speak = categorize_qoinames(alpm.qoinames)

        for (i_qoiname,qoiname) in enumerate(qoinames_oft)
            thmax = theme_ax()
            thmleg = theme_legend()
            fig = Figure(size=(700,300))
            lout = fig[1,1] = GridLayout()
            ax1 = Axis(lout[1,1]; thmax..., xscale=identity, xlabel="𝑡", title=label(phpm))
            Resemble.plot_qoi_spaghetti!(ax1, ense, scrd, alpm; qoispec=qoiname, tofs=(s->tofs(s,phpm)), dtofds=(ds->dtofds(ds,phpm)))
            leg = Legend(lout[1,2], ax1, qoislabel_standard(qoiname); thmleg...)
            save(joinpath(plotdir,"spaghetti_$(qoiname).png"), fig)
        end
    end
    if todo["plot_stats"]
        qoinames_oft,qoinames_oft_jac,qoinames_peak,qoinames_speak = categorize_qoinames(filter(qn->contains(String(qn),r"rm|pt"), alpm.qoinames))
        DS_simdir = joinpath(config["DS_simdir_presuf"][1], slug(tbhpm), config["DS_simdir_presuf"][2])
        DS_procdir = joinpath(DS_simdir,"processed")
        for (qoiname_oft,qoiname_peak) in zip(qoinames_oft,qoinames_peak)
            # --------- Compare to Body Statistics of DS ---------
            ccdf_oft_ref = jldopen(joinpath(DS_procdir,"bodystats_$(String(qoiname_peak)[1:1]).jld2"),"r") do f; return f["ccdfs"][qoiname_oft]; end
            # Ensemble's spread at target time 
            qoitargettime = let
                Nmemb = size(ense)
                qoitt = zeros(NFr,Nmemb)
                for memb = 1:size(ense)
                    isnap = findfirst(==(scrd.sime_target), Resemble.membsimes(ense,memb))
                    qoitt[memb] = scrd.qois[qoiname_oft][memb][isnap]
                end
                qoitt
            end
            statsfile_body = joinpath(procdir,"stats_$(qoiname_oft).jld2")
            figfile_body = joinpath(plotdir,"stats_$(qoiname_oft).png")
            Resemble.compute_plot_stats(qoitargettime, ense, scrd, phpm, alpm;
                                   statsfile=statsfile_body, figfile=figfile_body, 
                                   ccdf_ref=ccdf_oft_ref,
                                   qoilabel=qoislabel_standard(qoiname_oft),
                                   phpmlabel=label(phpm),
                                   recompute=true, replot=true)
            # Ensemble spread at peak time 
            statsfile_peak = joinpath(procdir,"stats_$(qoiname_peak).jld2")
            figfile_peak = joinpath(plotdir,"stats_$(qoiname_peak).png")
            qoi_peak = Resemble.load_qoi(ense, scrd, qoiname_peak) .|> (q->q[1])
            # Ensemble spread at peak time, compared to DS's tail statistics
            ccdf_peak_ref = jldopen(joinpath(DS_procdir,"stats_$(String(qoiname_peak)).jld2"), "r") do f
                return f["qoitailstats"][1].tast_pot_emp.ccdfcond
            end
            Resemble.compute_plot_stats(qoi_peak, ense, scrd, phpm, alpm;
                                   statsfile=statsfile_peak, figfile=figfile_peak, 
                                   ccdf_ref=ccdf_peak_ref,
                                   qoilabel=qoislabel_standard(qoiname_oft)*" peak",
                                   phpmlabel=label(phpm),
                                   recompute=true, replot=true)
        end
    end


       


    if todo["plot_tailstats"]
        # For each observable, plot its PDF for different lead times 
        # Need to load in the DS histograms as well
        thmax = theme_ax()
        thmleg = theme_legend()

        
        for qoiname = [:urm,:upt,:Erm,:Ept]
            i_blocksize = 1 # doesn't matter for the all_emp 
            tast_DS_all,tast_DS_peak = jldopen(joinpath(DS_procdir,"tailstats_$(qoiname).jld2"),"r") do ff 
                return [ff["qoitailstats"][i_blocksize][key] for key=[:tast_all_emp,:tast_pot_emp]]
            end
            qDS = trajectorize(uok->qoisfun_standard(uok,qoiname), uoksnaps_DS)
            function ccdfs_at_whorl(whorl)
                membs = Resemble.get_membs_by_whorl(whorl, scrd)
                isnap_target(memb) = alpm.sime_target-Resemble.get_sime_init(memb,ense)+1
                @assert all(scrd.perts[membs[1]] .== 0)
                qoi_nopert_jac = scrd.qois[qoiname*"_jac"][membs[1]]
                
                # Snapshots at target time 
                qoitarget = map(memb->scrd.qois[qoiname][memb][isnap_target(memb)], membs)
                ccdf_target = Resemble.CCDF_empirical(qoitarget)
                # Linear approximation at target time 
                qoitarget_linapprox = map(memb->scrd.qois[qoiname][memb][isnap_target(memb)] + sqrt(sum(scrd.perts[memb].^2))*qoi_nopert_jac[isnap_target(memb)], membs)
                ccdf_target_linapprox = Resemble.CCDF_empirical(qoitarget_linapprox)
                # Snapshots at peak time 
                isnap_peak(memb) = Int64(scrd.qois[qoiname*"_speak"][memb][]-Resemble.get_sime_init(memb,ense) + 1)
                qoi_peak = map(memb->scrd.qois[qoiname][memb][isnap_peak(memb)], membs)
                ccdf_peak = Resemble.CCDF_empirical(qoi_peak)
                qoi_peak_linapprox = map(memb->scrd.qois[qoiname][memb][isnap_peak(membs[1])] + qoi_nopert_jac[isnap_peak(memb)]*sqrt(sum(scrd.perts[memb].^2)), membs)
                ccdf_peak_linapprox = Resemble.CCDF_empirical(qoi_peak_linapprox)
                return (; ccdf_target,ccdf_target_linapprox,ccdf_peak,ccdf_peak_linapprox)
            end
            Nast = length(scrd.asts)
            ccdfs = map(ccdfs_at_whorl, 1:Nast)
            (; 
             ccdf_target,ccdf_target_linapprox, 
             ccdf_peak, ccdf_peak_linapprox
            ) = Resemble.unzipnt(ccdfs)
            fig = Figure(size=(750,250))
            lout = fig[1,1] = GridLayout()
            qsnapsmin = minimum(minimum.(scrd.qois[qoiname]))
            qsnapsmax = maximum(maximum.(scrd.qois[qoiname]))
            qpeaksmin = minimum(minimum.(scrd.qois[qoiname*"_peak"]))
            qpeaksmax = maximum(maximum.(scrd.qois[qoiname*"_peak"]))
            ax1 = Axis(lout[1,1]; thmax..., title=label(phpm)*", unconditional", xlabel=qoislabel_standard(qoiname; label_region=true), ylabel="CCDF", limits=((qsnapsmin,qsnapsmax), (-0.05,1.05)))
            ax2 = Axis(lout[1,2]; thmax..., title=label(phpm)*", peaks", xlabel=qoislabel_standard(qoiname), ylabel="CCDF", ylabelvisible=false, yticklabelsvisible=false, limits=((qpeaksmin,qpeaksmax), (-0.05,1.05)))
            for (whorl,ast) in enumerate(scrd.asts)
                for (ax,tast_DS,ccdfs,ccdfs_linapprox) in (
                                                               (ax1,tast_DS_all,ccdf_target,ccdf_target_linapprox),
                                                               (ax2,tast_DS_peak,ccdf_peak,ccdf_peak_linapprox))
                    if tast_DS.ccdfcond.levels[end] < ccdfs[whorl].levels[end]
                        println("boosting exceeded precedent")
                    end
                    scatterlines!(ax, ccdfs[whorl].levels, ccdfs[whorl].excprobs; markersize=3.0, linewidth=0.5, color=whorl, colormap=:roma10, colorrange=(1,length(scrd.asts)), label=@sprintf("%.1f",dtofds(ast,phpm)))
                    scatterlines!(ax, ccdfs_linapprox[whorl].levels, ccdfs_linapprox[whorl].excprobs; markersize=3.0, linewidth=0.5, color=whorl, colormap=:roma10, colorrange=(1,length(scrd.asts)), linestyle=(:dash,:dense))
                    lines!(ax, tast_DS.ccdfcond.levels, tast_DS.ccdfcond.excprobs; color=:black, linestyle=(:dash,:dense), )
                    hlines!(ax, [0, 1]; color=:grey79, linewidth=1.5)
                end
            end
            leg1 = Legend(lout[1,3], ax1, "AST"; thmleg...)
            colgap!(lout, 1, 0)
            save(joinpath(plotdir, @sprintf("ccdfs_%s.png", qoiname)), fig)
        end
    end
    if todo["plot_error_growth"]
        distfun(u1,u2) = sqrt.(2 .* energy(u1 .- u2))
        minpertmag = jldopen(ense.memblist[1].fdic.traj_filepath, "r") do f
            mpm = NFr(Inf)
            for t = 2:size(f["uoksnaps"],2)
                mpm = min(mpm, distfun(f["uoksnaps"][:,t-1],f["uoksnaps"][:,t]))
            end
            return mpm/100
        end
        for whorl=1:min(5,alpm.Nwhorl[])
            plot_error_growth(ense, scrd, phpm, alpm; distfun, plotdir, procdir, whorl, pert_wavenums=phpm.pert_wavenums, minpertmag)
        end
    end
    
end


function main_brtbh()
    config = TOML.parsefile("config_Branching_TruncatedBurgersHopf.toml")
    for nextsplitrule = (Resemble.RandomSplitSameTerm(), Resemble.BinaryTree(), Resemble.RandomSplitSameDuration())
        run_Branching_TBH(config, nextsplitrule)
    end
end

