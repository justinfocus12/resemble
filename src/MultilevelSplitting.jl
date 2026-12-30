# A collection of Boostings, with a to-be-implemented rule of which tree and which leaf to split next (note that splitting a leaf spawns a new tree) 
# - should be flexible enough to allow Bayesian optimization
struct FixedParent{NFr<:Real} <: AbstractNextSplitRule
    parentmemb::Int64
    sime_split::Int64
end
struct FixedThreshold{NFr<:Real} <: AbstractNextSplitRule 
    threshold::NFr
end
struct TowardUniformCrossCounts{NFr<:Real} <: AbstractNextSplitRule end
function slug(nsr::TowardUniformCrossCounts); return "TUX"; end
struct CycleThroughLevels{NFr<:Real} <: AbstractNextSplitRule 
    splitfrac::NFr
end
function slug(nsr::CycleThroughLevels); return "CTL"; end
struct AdaptivelyRaiseLevel{NFr<:Real} <: AbstractNextSplitRule 
    splitfrac::NFr
end
function slug(nsr::AdaptivelyRaiseLevel{NFr}) where NFr<:Real; return replace(@sprintf("ARL%g", nsr.splitfrac), "."=>"p"); end
abstract type AbstractSubsetTest end 
#
Base.@kwdef struct MultilevelSplittingParams{NFr<:Real} <: AbstractAlgoParams
    branalpm::BranchingParams{NFr}
    Nbran::Int64 # 
    ast::Int64
    astran::Int64 # range of random adjustments to AST 
    astprepeak::Bool
    horizon::Int64
end
function slug(alpm::MultilevelSplittingParams{NFr}) where NFr<:Real
    return "MS_nbr$(alpm.Nbran)_ast$(alpm.ast)pm$(alpm.astran)-$(alpm.astprepeak ? "PCT" : "TXT")_nsr$(slug(alpm.branalpm.nextsplitrule))" # peak-cresting time or threshold-crossing time 
end
function label(alpm::MultilevelSplittingParams{NFr}, dtofds::Function=identity; shorthand=false) where NFr<:Real
    if shorthand
        s = @sprintf("MS, 𝐴 = %.1f, 𝑁 = %d", dtofds(alpm.ast), alpm.Nbran)
    else
        s = @sprintf("MS, 𝐴 = %.1f±%.1f, 𝑁 = %d", dtofds(alpm.ast), dtofds(alpm.astran), alpm.Nbran)
    end
    return s
end

function compute_membscore(qois::NamedTuple{qoinames,NTuple{Nqoi,Array{NFr}}}, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where {NFr<:Real,qoinames,Nqoi} end # Important that this ONLY be a function of qois 


Base.@kwdef struct MultilevelSplittingScorecard{NFr<:Real} <: AbstractScorecard{NFr}
    # Same structure as BranchingScorecard, but each field gets concatenated 
    # convenience arrays to track tree structure 
    rng::Random.AbstractRNG = Random.MersenneTwister(914)
    branscrds::Vector{BranchingScorecard{NFr}} 
    levelfluxes::Vector{NFr} 
    scorelevels::Vector{NFr}
    scorelevel_base::NFr
    returnperiod_base::NFr
    bran_by_memb::Vector{Int64} = [] # which Branching each member belongs to 
    membs_by_bran::Vector{Vector{Int64}} = []
    branrank_by_memb::Vector{Int64} = [] # get a member's address within its branch 
    membscores::Vector{Vector{NFr}} = [] #
    membscore_peaks::Vector{NFr} = []
    membweights::Vector{NFr} = []
    parentpool::Vector{Int64} = []
    parentqueue::DaSt.Queue{Int64} = DaSt.Queue{Int64}() # stores both parents and their weights 
end
function get_membqois(memb::Int64, scrd::MultilevelSplittingScorecard{NFr}) where NFr<:Real
    branrank = scrd.branrank_by_memb[memb]
    home_bran = scrd.bran_by_memb[memb]
    return get_membqois(branrank, scrd.branscrds[home_bran])
end
function fullsize(scrd::MultilevelSplittingScorecard{NFr}) where NFr<:Real
    return sum(s->s.Nleaf_limit[], scrd.branscrds)
end
function grow_capacity!(scrd::MultilevelSplittingScorecard{NFr}, Nleaf_limit::Int64) where NFr<:Real #whorlcaps::Vector{Int64}, asts::Vector{Int64}) where NFr<:Real
    for branscrd = scrd.branscrds
        branscrd.Nleaf_limit[] = Nleaf_limit
    end
end
function terminate(ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    # max limit 
    if size(ense) >= fullsize(scrd)
        return true
    end
    # stalled  due to low diversity
    if length(unique(scrd.bran_by_memb[findall(scrd.membscore_peaks .> scrd.scorelevels[end])])) < 2
        return true
    end
    if length(unique(filter(>(scrd.scorelevels[end]), scrd.membscore_peaks))) < 2
        return true
    end
    return false
end
function initialize_ensemble(
        branscrds_init::Vector{BranchingScorecard{NFr}},
        fdics_root::Vector{<:AbstractMemberFDIC}, 
        alpm::MultilevelSplittingParams{NFr}, 
        phpm::AbstractPhysicsParams{NFr},
        ;
        scorelevel_base::NFr,
        returnperiod_base::NFr,
        rngseed::Int64,
        scorelevels_overbase::Ornt{Vector{NFr}} = nothing,
        Nscorelevels::Int64 = 7, # only relevant is scoreleveis is nothing
    ) where NFr<:Real
    Nbran = length(branscrds_init)
    z = zip(map(bran->initialize_ensemble(branscrds_init[bran], fdics_root[bran], alpm.branalpm, phpm.branphpm), 1:Nbran)...)
    branenses,branscrds  = z
    membscores = map(bran->compute_membscore(
                                             get_membqois(1, branscrds[bran]), 
                                             alpm, phpm
                                            ), 
                     1:Nbran
                    )
    membscore_peaks = map(s->maximum(filter(!isnan,s)), membscores)
    membweights = ones(NFr, Nbran)
    if isnothing(scorelevels_overbase)
        scoremin,scoremax = extrema(membscore_peaks)
        @assert scoremin > scorelevel_base
        scorelevels_overbase = NFr.(collect(range(
                                                  0.5*(scorelevel_base + scoremin),
                                                  1.05*scoremax-0.05*scoremin; 
                                                  length=Nscorelevels+1
                                                 )[2:end]
                                           )
                                   )
    elseif length(scorelevels_overbase) > 0
        @assert scorelevels_overbase[1] > scorelevel_base
    end
    scorelevels = vcat(scorelevel_base, scorelevels_overbase)

    levelfluxes = zeros(NFr,length(scorelevels))
    ense = reduce(cat, branenses)
    # TODO need to pass arguments more pedantically, understand the rules of constructing kwdef structs
    rng = Random.MersenneTwister(rngseed)
    scrd = MultilevelSplittingScorecard(; 
                                        rng,
                                        branscrds=[branscrds...], 
                                        levelfluxes,
                                        scorelevels,
                                        scorelevel_base,
                                        returnperiod_base,
                                        bran_by_memb=collect(1:Nbran), 
                                        membs_by_bran = map(bran->[bran], 1:Nbran),
                                        branrank_by_memb = ones(Int64, Nbran),
                                        membscores, 
                                        membscore_peaks, 
                                        membweights,
                                        parentpool = Int64[],
                                        parentqueue = DaSt.Queue{Int64}(),
                                       )
    compute_fluxes!(scrd)
    return ense,scrd
end

function compute_fluxes!(scrd::MultilevelSplittingScorecard{NFr}) where NFr<:Real
    for (ilevel,scorelevel) in enumerate(scrd.scorelevels)
        scrd.levelfluxes[ilevel] = sum(scrd.membweights .* (scrd.membscore_peaks .> scorelevel))
    end
end

function get_sime_upcross(threshold::NFr, memb::Int64, scrd::MultilevelSplittingScorecard{NFr}, ense::Ensemble) where NFr<:Real
    score = scrd.membscores[memb]
    simes = membsimes(memb, ense)
    return simes[findfirst(s->(!isnan(s)&&(s>threshold)), score)]
end

function set_next_split(rule::FixedThreshold{NFr}, ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    acceptance_test(membqois, alpm, phpm) = (maximum(filter(!isnan,compute_membscore(membqois, alpm, phpm))) > rule.threshold)
    empty!(scrd.parentpool)
    append!(scrd.parentpool, findall(>(rule.threshold), scrd.membscore_peaks))
    cumsum_weights = cumsum(scrd.membweights[scrd.parentpool])
    U = rand(scrd.rng, NFr)*cumsum_weights[end]
    parentmemb = livemembs[searchsortedfirst(cumsum_weights, U)]
    sime_init = get_sime_init(ense.memblist[parentmemb].fdic)
    sime_term = get_sime_term(ense.memblist[parentmemb].fdic)
    sime_ref = (
                alpm.astprepeak ? 
                sime_init - 1 + argmax(replace(scrd.membscores[parentmemb], NaN=>-Inf)) : 
                get_sime_upcross(rule.threshold, parentmemb, scrd, ense)
               )
    ast = alpm.ast + rand(scrd.rng, [-1,0,1])*alpm.astran
    sime_split = clamp(sime_ref-ast, sime_init, sime_ref-1)
    childmemb = size(ense)+1
    new_weights_parentpool,new_weight_childmemb = adjust_weights(parentmemb, childmemb, parentpool, ense, scrd, alpm, phpm)
    new_weights = vcat(new_weights_parentpool,new_weight_childmemb)
    return (; parentmemb, sime_split, new_weights, acceptance_test)
end

function adjust_weights(parentmemb::Int64, childmemb::Int64, parentpool::Vector{Int64}, ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    # Determine when to split 
    childweight = scrd.membweights[parentmemb]
    weightsum_old = sum(scrd.membweights[parentpool]) 
    reweighting_factor = 1 / (1 + childweight/weightsum_old)
    new_weights_parentpool = scrd.membweights[parentpool] .* reweighting_factor
    new_weight_childmemb = childweight * reweighting_factor
    return new_weights_parentpool,new_weight_childmemb
end

function set_next_split(rule::CycleThroughLevels{NFr}, ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    Nanc = length(scrd.branscrds)
    Nsplit = clamp(round(Int64, rule.splitfrac*Nanc), 1, Nanc-1)
    Ndesc = size(ense)-Nanc
    levmax = findlast(<(maximum(scrd.membscore_peaks)), scrd.scorelevels)
    Ngen = div(Ndesc,Nsplit)
    ilev_base = 1 + mod(Ngen, levmax)
    threshold = scrd.scorelevels[ilev_base]
    fluxes_unweighted = sum(scrd.membscore_peaks .> scrd.scorelevels'; dims=1)[1,:]
    println("fluxes_unweighted' = $(collect(fluxes_unweighted'))")
    return set_next_split(FixedThreshold(threshold), ense, scrd, alpm, phpm)
end

function set_next_split(rule::AdaptivelyRaiseLevel{NFr}, ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    if isempty(scrd.parentqueue)
        livemembs = findall(scrd.membscore_peaks .> scrd.scorelevels[end])
        Nlive = length(livemembs)
        livescores = scrd.membscore_peaks[livemembs]
        liveorder = sortperm(livescores)
        Ncull = max(1, floor(Int64,rule.splitfrac*Nlive))
        Nclone = Nlive - Ncull
        newlevel = (livescores[liveorder[Ncull]]+livescores[liveorder[Ncull+1]])/2
        Nclone = sum(>(newlevel), livescores)
        Ncull = Nlive - Nclone
        @assert Nclone >= 1
        push!(scrd.scorelevels, newlevel)
        empty!(scrd.parentpool)
        append!(scrd.parentpool, livemembs[liveorder[Ncull+1:end]])
        randorder = Random.randperm(scrd.rng, Nclone)
        for k = 1:Nclone
            parentmemb = scrd.parentpool[randorder[mod(k-1,Nclone)+1]]
            DaSt.enqueue!(scrd.parentqueue,parentmemb)
        end
    end
    parentmemb = DaSt.dequeue!(scrd.parentqueue)
    sime_init = get_sime_init(ense.memblist[parentmemb].fdic)
    sime_term = get_sime_term(ense.memblist[parentmemb].fdic)
    sime_ref = (
                alpm.astprepeak ? 
                sime_init - 1 + argmax(replace(scrd.membscores[parentmemb], NaN=>-Inf)) : 
                get_sime_upcross(scrd.scorelevels[end], parentmemb, scrd, ense)
               )
    sime_split = clamp(round(Int64, (sime_ref - alpm.ast)*(1+0.0*(1*rand(scrd.rng, NFr)-1))), sime_init, sime_ref-1)
    childmemb = size(ense)+1
    new_weights_parentpool,new_weight_childmemb = adjust_weights(parentmemb, childmemb, scrd.parentpool, ense, scrd, alpm, phpm)
    new_weights = deepcopy(scrd.membweights)
    new_weights[scrd.parentpool] .= new_weights_parentpool
    push!(new_weights, new_weight_childmemb)
    acceptance_test(membqois, alpm, phpm) = (maximum(filter(!isnan,compute_membscore(membqois, alpm, phpm))) > scrd.scorelevels[end])
    return (; parentmemb, sime_split, new_weights, acceptance_test)
end

function set_next_split(rule::TowardUniformCrossCounts{NFr}, ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    fluxes_unweighted = sum(scrd.membscore_peaks .> scrd.scorelevels'; dims=1)[1,:]
    println("fluxes_unweighted' = $(fluxes_unweighted')")
    ilev_target = something(findfirst(==(0), fluxes_unweighted), argmin(diff(fluxes_unweighted)./fluxes_unweighted[1:end-1]) + 1)
    ilev_base = ilev_target - 1
    threshold = scrd.scorelevels[ilev_base]
    return set_next_split(FixedThreshold(threshold), ense, scrd, alpm, phpm)
end



function extend_ensemble!(ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    parentmemb,sime_split,new_weights,acceptance_test = set_next_split(alpm.branalpm.nextsplitrule, ense, scrd, alpm, phpm)
    fdic = build_fdic(ense, scrd, alpm, phpm, parentmemb, sime_split)
    evolve_algo_state!(ense, scrd, fdic, alpm, phpm, new_weights, acceptance_test; parentmemb)
end

function evolve_algo_state!(ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, fdic::AbstractMemberFDIC, alpm::MultilevelSplittingParams{NFr}, phpm::AbstractPhysicsParams{NFr}, new_weights::Vector{NFr}, acceptance_test::Function; parentmemb::Int64) where NFr<:Real
    home_bran = scrd.bran_by_memb[parentmemb]
    branense, = get_subensemble(ense, scrd.membs_by_bran[home_bran])
    evolve_algo_state!(branense, scrd.branscrds[home_bran], fdic, alpm.branalpm, phpm.branphpm; parentmemb=scrd.branrank_by_memb[parentmemb])

    add_member!(ense, EnsembleMember(fdic, get_sime_init(fdic), get_duration(fdic)); parentmemb)
    push!(scrd.bran_by_memb, home_bran)
    push!(scrd.membs_by_bran[home_bran], size(ense))
    branrank = size(scrd.branscrds[home_bran])
    push!(scrd.branrank_by_memb, branrank)
    push!(scrd.membscores, compute_membscore(
                                             get_membqois(branrank, scrd.branscrds[home_bran]), 
                                             alpm, phpm
                                            )
         ) #branrank, scrd.branscrds[home_bran], branense, alpm, phpm))
    push!(scrd.membscore_peaks, maximum(filter(!isnan, scrd.membscores[end])))

    childmemb = size(ense)
    accept = acceptance_test(get_membqois(childmemb, scrd), alpm, phpm)
    if accept
        scrd.membweights .= new_weights[1:end-1]
        push!(scrd.membweights, new_weights[end])
    else
        push!(scrd.membweights, 0)
    end
    @printf(
            "(level,parent,child-parent)score = (%.1E,%.1E,%+.1E)\n", 
            scrd.scorelevels[end], 
            scrd.membscore_peaks[parentmemb], 
            scrd.membscore_peaks[childmemb]-scrd.membscore_peaks[parentmemb]
           )
end

# --------------- analysis -------------
function get_target_qoisnaps(ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, qoiname_oft::Symbol, isnaps_of_interest::Ornt{Vector{Int64}}=nothing) where NFr<:Real
    qois_at_target = [zeros(NFr, size(branscrd)) for branscrd=scrd.branscrds]
    for (bran,branscrd) in enumerate(scrd.branscrds)
        for (branmemb,memb) in enumerate(scrd.membs_by_bran[bran])
            isnap = isnothing(isnaps_of_interest) ? branscrd.sime_target - get_sime_init(ense.memblist[memb].fdic) + 1 : isnaps_of_interest[memb]
            qois_at_target[bran][branmemb] = branscrd.qois[qoiname_oft][branmemb][isnap]
        end
    end
    return qois_at_target
end

function plot_aggregate_tailstats(
        alpm::MultilevelSplittingParams{NFr},
        ;
        statsfiles::Vector{String}, 
        qoilabel::String, 
        figlabel::String, 
        figfile::String, 
        tailstats_ref=nothing, 
        replot::Bool=true, 
        dtofds::Function=identity,
        labelinflation::Number=1,
    ) where NFr<:Real
    get_tast(irun) = jldopen(statsfiles[irun],"r") do f
        (; (kw=>f[string(kw)] for kw=[:tailstats_ms_anconly,:tailstats_ms_unweighted,:tailstats_ms,:cost_anconly,:cost_ms])...)
    end
    Nrun = length(statsfiles)
    zz = Resemble.unzipnt(map(get_tast, 1:Nrun))
    (;tailstats_ms_anconly,tailstats_ms_unweighted,tailstats_ms,cost_anconly,cost_ms,) = Resemble.unzipnt(map(get_tast, 1:Nrun))

    # Aggregate 

    fig = Figure(size=(420,320))
    lout = fig[1,1] = GridLayout()
    thmax = theme_ax(; labelinflation)
    ax = Axis(lout[1,1]; thmax..., xlabel="Return period", ylabel=qoilabel, ylabelrotation=0, xscale=log10, title=figlabel)
    for irun = 1:Nrun
        labelargs_anconly = irun==1 ? (; label=@sprintf("Ancestors\n%.1E",dtofds(mean(cost_anconly)))) : (;)
        labelargs_ms = irun==1 ? (; label=@sprintf("MS\n%.1E",dtofds(mean(cost_ms)))) : (;)
        labelargs_ms_unweighted = irun==1 ? (; label="MS\nunweighted") : (;)
        scatterlines!(ax, dtofds.(tailstats_ms_anconly[irun].retpers), tailstats_ms_anconly[irun].ccdfcond.levels; color=:dodgerblue, labelargs_anconly...,markersize=1)
        scatterlines!(ax, dtofds.(tailstats_ms[irun].retpers), tailstats_ms[irun].ccdfcond.levels; color=:red, labelargs_ms..., markersize=1, linewidth=0.25)
        #scatterlines!(ax, dtofds.(tailstats_ms_unweighted[irun].retpers), tailstats_ms_unweighted[irun].ccdfcond.levels; color=:purple, labelargs_ms_unweighted..., markersize=1)
    end
    # TODO aggregate into a super-ensemble 
    levels_lo,levels_hi = zip(map(ts->ts.ccdfcond.levels[[1,end]], tailstats_ms)...)
    levels_combined = sort(unique(reduce(vcat, (ts.ccdfcond.levels for ts=tailstats_ms)))) #collect(range(minimum(levels_lo)+eps(NFr),maximum(levels_hi)-eps(NFr); length=60))
    levels_combined[end] -= eps(NFr)
    ccdfs_interp = map(ts->interp_ccdf(ts.ccdfcond, levels_combined), tailstats_ms)
    ccdf_combined = CCDF(levels_combined, reduce(.+, map(c->c.excprobs./Nrun, ccdfs_interp)))
    returnperiod_base = minimum(tast->tast.retpers[1], tailstats_ms)
    tailstats_combined = TailStatistics(returnperiod_base, NFr(alpm.horizon), ccdf_combined)
    @infiltrate
    if !isnothing(tailstats_ref)
        scatterlines!(ax, dtofds.(tailstats_ref.retpers), tailstats_ref.ccdfcond.levels; color=:black, label=@sprintf("DS\n%.1E",dtofds(maximum(filter(isfinite, tailstats_ref.retpers)))), linestyle=(:dash,:dense), markersize=1)
    end
    scatterlines!(ax, dtofds.(tailstats_combined.retpers), tailstats_combined.ccdfcond.levels; color=:red, label=@sprintf("%d×MS mean\n%.1E", Nrun, dtofds(sum(cost_ms))), linestyle=:solid, markersize=1, linewidth=2)
    axislegend(ax; theme_legend(; labelinflation)..., position=:rb)
    save(figfile,fig)
end


function compute_plot_tailstats(
        ense::Ensemble, scrd::MultilevelSplittingScorecard{NFr}, alpm::MultilevelSplittingParams{NFr}, 
        ; 
        qoitarget_spec::Union{Nothing,Vector{NFr},Function},
        qoilabel::String, figlabel::String, statsfile::String, figfile::String, 
        tailstats_ref=nothing, recompute::Bool=true, replot::Bool=true, dtofds::Function=identity,
        labelinflation::Number=1,
    ) where NFr<:Real
    if recompute
        Nbran = length(scrd.branscrds)

        ancs = map(bran->scrd.membs_by_bran[bran][1], 1:Nbran)
        qoitarget = (
                     isnothing(qoitarget_spec) ? scrd.membscore_peaks : 
                     isa(qoitarget_spec, Vector{NFr}) ? qoitarget_spec : 
                     isa(qoitarget_spec, Function) ? map(memb->qoitarget_spec(get_membqois(memb,scrd)), 1:size(ense)) : 
                     error()
                    )
        qoitarget_peaks = map(memb->maximum(filter(!isnan, qoitarget[memb])), 1:size(ense))
        ccdfcond_emp_anconly = CCDF_empirical(qoitarget_peaks[ancs]; xlo=scrd.scorelevel_base)
        println("Max anc score = $(maximum(qoitarget_peaks[ancs]))")
        tailstats_ms_anconly = TailStatistics(scrd.returnperiod_base, NFr(alpm.horizon), ccdfcond_emp_anconly)
        
        membs_valid = findall(>(scrd.scorelevel_base), scrd.membscore_peaks)
        ccdfcond_emp_unweighted = CCDF_empirical(qoitarget_peaks[membs_valid]) 
        tailstats_ms_unweighted = TailStatistics(scrd.returnperiod_base, NFr(alpm.horizon), ccdfcond_emp_unweighted)

        ccdfcond_emp = CCDF_empirical_fixedweights(qoitarget_peaks[membs_valid], scrd.membweights[membs_valid]; xlo=scrd.scorelevel_base) # unweighted
        tailstats_ms = TailStatistics(scrd.returnperiod_base, NFr(alpm.horizon), ccdfcond_emp)
        @infiltrate

        cost_anconly = (scrd.returnperiod_base + alpm.horizon) * length(ancs) 
        cost_ms = cost_anconly + (size(ense)-length(ancs)) * alpm.horizon

        jldopen(statsfile,"w") do f
            f["tailstats_ms_anconly"] = tailstats_ms_anconly
            f["tailstats_ms_unweighted"] = tailstats_ms_unweighted
            f["tailstats_ms"] = tailstats_ms
            f["cost_anconly"] = cost_anconly
            f["cost_ms"] = cost_ms
        end
    end
    if replot
        (
         tailstats_ms_anconly,
         tailstats_ms_unweighted,
         tailstats_ms,
         cost_anconly,
         cost_ms,
        ) = jldopen(statsfile,"r") do f
            (
             f["tailstats_ms_anconly"],
             f["tailstats_ms_unweighted"],
             f["tailstats_ms"],
             f["cost_anconly"],
             f["cost_ms"],
            )
        end

        fig = Figure(size=(400,500))
        lout = fig[1,1] = GridLayout()
        thmax = theme_ax(; labelinflation)
        ax = Axis(lout[1,1]; thmax..., xlabel="Return period", ylabel="Return level", xscale=log10, title=figlabel)

        scatterlines!(ax, dtofds.(tailstats_ms_anconly.retpers), tailstats_ms_anconly.ccdfcond.levels; color=:dodgerblue, label=@sprintf("Ancestors\n%.1E",dtofds(cost_anconly)),markersize=1)
        scatterlines!(ax, dtofds.(tailstats_ms.retpers), tailstats_ms.ccdfcond.levels; color=:red, label=@sprintf("MS\n%.1E",dtofds(cost_ms)),markersize=1, linewidth=0.25)
        #scatterlines!(ax, dtofds.(tailstats_ms_unweighted.retpers), tailstats_ms_unweighted.ccdfcond.levels; color=:purple, label="MS\nunweighted",markersize=1)
        if !isnothing(tailstats_ref)
            scatterlines!(ax, dtofds.(tailstats_ref.retpers), tailstats_ref.ccdfcond.levels; color=:black, label="DS", linestyle=(:dash,:dense), markersize=1)
        end
        hlines!(ax, scrd.scorelevels; color=:grey79)
        axislegend(ax; theme_legend(; labelinflation)...)
        save(figfile,fig)
    end
end



function plot_qoi_spaghetti!(
        ax::Axis,
        ense::Ensemble, 
        scrd::MultilevelSplittingScorecard{NFr}, 
        alpm::MultilevelSplittingParams{NFr}, 
        ;
        qoispec::Union{Symbol,Function},
        bran::Int64,
        tofs::Function, # time as a function of sime 
        dtofds::Function, # time as a function of sime 
    ) where NFr<:Real
    membs = findall(==(bran),scrd.bran_by_memb)
    branense,vmap = get_subensemble(ense,membs)
    branscrd = scrd.branscrds[bran]
    plot_qoi_spaghetti!(ax, branense, branscrd, alpm.branalpm; qoispec, tofs, dtofds)
end

