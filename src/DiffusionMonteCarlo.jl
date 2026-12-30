struct ExponentialTilt <: AbstractNextSplitRule
    inversetemp  # exp(inversetemp * score) 
end
function slug(nextsplitrule::ExponentialTilt); return @sprintf("%.1f",nextsplitrule.inversetemp); end

Base.@kwdef struct DiffusionMonteCarloParams{NFr<:Real} <: AbstractAlgoParams
    branalpm::BranchingParams{NFr}
    Nbran::Int64 # number of distinct families which will lead to a new lineage 
    horizon_pergen::Int64 # How long a single generation lasts 
    Ngen::Int64 # How many generations (assume for simplicity all generations have same age, as set by the global branalpm algorithm) 
end
function slug(alpm::DiffusionMonteCarloParams{NFr}) where NFr<:Real
    return replace(@sprintf("DMC_nbr%d_gen%d_hrz%d_ivt%.1f", alpm.Nbran, alpm.Ngen, alpm.horizon_pergen, alpm.branalpm.nextsplitrule.inversetemp), "."=>"p")
end
function label(alpm::DiffusionMonteCarloParams{NFr}) where NFr<:Real
    tilt = alpm.branalpm.nextsplitrule.inversetemp
    return @sprintf("DMC, 𝑁 = %d, β = %.1f%s", alpm.Nbran, tilt, tilt==0 ? " (UNTILTED)" : "", )
end
function compute_membscore(
        qois_lineage, #::NamedTuple{qoinames,NTuple{Nqoi,Array{NFr}}}, # full history of qois
        alpm, #::DiffusionMonteCarloParams{NFr}, 
        phpm, #::AbstractPhysicsParams{NFr},
    )# where {NFr<:Real,qoinames,Nqoi}
end

Base.@kwdef struct DiffusionMonteCarloScorecard{NFr<:Real} <: AbstractScorecard{NFr}
    rng::Random.AbstractRNG = Random.MersenneTwister(914)
    branscrds::Vector{BranchingScorecard{NFr}} 
    # Track which member belongs to which branch 
    bran_by_memb::Vector{Int64}
    membs_by_bran::Vector{Vector{Int64}} = []
    branrank_by_memb::Vector{Int64} = [] # get a member's address within its branch 
    # Track which generation each branch comes from 
    gen_by_memb::Vector{Int64}
    membs_by_gen::Vector{Vector{Int64}} = []

    membscores::Vector{Vector{NFr}} = [] # this includes the lineage 
    membweights::Vector{NFr} = [] # this also includes the lineage, and will be used for estimators at the end time 
    returnperiod_base::NFr

    parentqueue::DaSt.Queue{Tuple{Int64,NFr}} = DaSt.Queue{Tuple{Int64,NFr}}() # stores both parents and their weights 
    qoi_lineages::Vector{NamedTuple} = []
                        # NamedTuple{
                        #            qoinames,
                        #            NTuple{
                        #                   Nqoi,
                        #                   Vector{NFr}
                        #                  }
                        #           }
                        #} where {qoinames,Nqoi} = []
end
function terminate(ense::Ensemble, scrd::DiffusionMonteCarloScorecard{NFr}, alpm::DiffusionMonteCarloParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    return size(ense) == alpm.Ngen * alpm.Nbran
end

function get_membqois(memb::Int64, scrd::DiffusionMonteCarloScorecard{NFr}) where NFr<:Real
    branrank = scrd.branrank_by_memb[memb]
    home_bran = scrd.bran_by_memb[memb]
    return get_membqois(branrank, scrd.branscrds[home_bran])
end
function get_qois_lineage(leafmemb::Int64, ense::Ensemble, scrd::DiffusionMonteCarloScorecard{NFr}, alpm::DiffusionMonteCarloParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    bran = scrd.bran_by_memb[leafmemb]
    branscrd = scrd.branscrds[bran]
    qoinames = alpm.branalpm.qoinames
    qoi_lineages = (; (qoiname=>DaSt.Stack{Array{NFr}}() for qoiname=qoinames)...)
    ancs = [leafmemb]
    while length(ancs) == 1
        ancqois = get_membqois(scrd.branrank_by_memb[ancs[]], branscrd)
        for qoiname = qoinames
            push!(qoi_lineages[qoiname], ancqois[qoiname])
        end
        ancs = Graphs.inneighbors(ense.famtree, ancs[])
    end
    qois_lineage = (; (qoiname=>reduce(catclip, qoi_lineages[qoiname]) for qoiname=qoinames)...)
    return qois_lineage
end
function fullsize(scrd::DiffusionMonteCarloScorecard{NFr}, alpm::DiffusionMonteCarloParams{NFr}, ) where NFr<:Real
    return alpm.Ngen * alpm.Nbran 
end

function initialize_ensemble(
        branscrds_init::Vector{BranchingScorecard{NFr}}, # these are not populated yet 
        fdics_root::Vector{<:AbstractMemberFDIC}, 
        alpm::DiffusionMonteCarloParams{NFr}, 
        phpm::AbstractPhysicsParams{NFr},
        ;
        rngseed::Int64,
        returnperiod_base::NFr,
    ) where NFr<:Real
    z = zip(map(bran->initialize_ensemble(branscrds_init[bran], fdics_root[bran], alpm.branalpm, phpm.branphpm), 1:alpm.Nbran)...)
    branenses,branscrds  = z
    membscores = map(bran->compute_membscore(
                                             get_membqois(1, branscrds[bran]), 
                                             alpm, phpm
                                            ), 
                     1:alpm.Nbran
                    )
    membweights = ones(NFr, alpm.Nbran) # all parents get same weight. Their descendants will have different weights
    ense = reduce(cat, branenses)
    rng = Random.MersenneTwister(rngseed)
    scrd = DiffusionMonteCarloScorecard{NFr}(; 
                                             rng,
                                             branscrds=[branscrds...], 
                                             bran_by_memb=collect(1:alpm.Nbran), 
                                             membs_by_bran = map(bran->[bran], 1:alpm.Nbran),
                                             branrank_by_memb = ones(Int64, alpm.Nbran),
                                             gen_by_memb = ones(Int64, alpm.Nbran),
                                             membs_by_gen = [collect(1:alpm.Nbran)],
                                             membscores, 
                                             membweights,
                                             returnperiod_base
                                            )
    return ense,scrd
end

function compute_membscore_softmax(sibling_membscores::Vector{Vector{NFr}}, sibling_membweights::Vector{NFr}, inversetemp::NFr) where NFr<:Real
    Nsib = length(sibling_membscores)
    tilted_membscore_terms = map(isib->inversetemp*sibling_membscores[isib][end]+log(sibling_membweights[isib]), 1:Nsib)
    return softmax(tilted_membscore_terms)
end

function set_next_split(rule::ExponentialTilt, ense::Ensemble, scrd::DiffusionMonteCarloScorecard{NFr}, alpm::DiffusionMonteCarloParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    if isempty(scrd.parentqueue)
        # sample however many parents are needed per generation, with weights given by softmax
        Ngen = length(scrd.membs_by_gen)
        membs_leaf = scrd.membs_by_gen[Ngen]
        membweights_leaf = scrd.membweights[membs_leaf] 
        split_probs = compute_membscore_softmax(scrd.membscores[membs_leaf], membweights_leaf, alpm.branalpm.nextsplitrule.inversetemp) #softmax(rule.inversetemp.*scrd.membscores[membs_leaf])
        membweights_leaf ./= sum(membweights_leaf)
        probs_cum = cumsum(split_probs)
        Us = Random.rand(scrd.rng, NFr, alpm.Nbran)
        for i = 1:alpm.Nbran
            leaf = searchsortedfirst(probs_cum, Us[i])
            DaSt.enqueue!(
                          scrd.parentqueue, 
                          (membs_leaf[leaf], scrd.membweights[membs_leaf[leaf]]/split_probs[leaf]/alpm.Nbran),
                         )
        end
    end
    parentmemb,childweight = DaSt.dequeue!(scrd.parentqueue)
    fdic_parent = ense.memblist[parentmemb].fdic
    sime_split = get_sime_term(fdic_parent) 
    # Reweight only the trajectoreies of this generation so far 
    return (; parentmemb,sime_split,childweight)
end

function extend_ensemble!(ense::Ensemble, scrd::DiffusionMonteCarloScorecard{NFr}, alpm::DiffusionMonteCarloParams{NFr}, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    (; parentmemb,sime_split,childweight) = set_next_split(alpm.branalpm.nextsplitrule, ense, scrd, alpm, phpm)
    fdic = build_fdic(ense, scrd, alpm, phpm, parentmemb, sime_split)
    evolve_algo_state!(ense, scrd, fdic, alpm, phpm, childweight; parentmemb)
end

function evolve_algo_state!(ense::Ensemble, scrd::DiffusionMonteCarloScorecard{NFr}, fdic::AbstractMemberFDIC, alpm::DiffusionMonteCarloParams{NFr}, phpm::AbstractPhysicsParams{NFr}, childweight::NFr; parentmemb::Int64) where NFr<:Real
    home_bran = scrd.bran_by_memb[parentmemb]
    branense,_ = get_subensemble(ense, scrd.membs_by_bran[home_bran])
    branscrd = scrd.branscrds[home_bran]
    evolve_algo_state!(branense, scrd.branscrds[home_bran], fdic, alpm.branalpm, phpm.branphpm; parentmemb=scrd.branrank_by_memb[parentmemb])

    add_member!(ense, EnsembleMember(fdic, get_sime_init(fdic), get_duration(fdic)); parentmemb)
    childmemb = size(ense)
    push!(scrd.bran_by_memb, home_bran)
    push!(scrd.membs_by_bran[home_bran], size(ense))
    branrank = size(branscrd)
    push!(scrd.branrank_by_memb, branrank)
    # to evaluate score, need to assemble all the ancestors' qois 

    qoinames = alpm.branalpm.qoinames
    qoi_lineages = (; (qoiname=>DaSt.Stack{Array{NFr}}() for qoiname=qoinames)...)
    ancs = [childmemb]
    while length(ancs) == 1
        ancqois = get_membqois(scrd.branrank_by_memb[ancs[]], branscrd)
        for qoiname = qoinames
            push!(qoi_lineages[qoiname], ancqois[qoiname])
        end
        ancs = Graphs.inneighbors(ense.famtree, ancs[])
    end
    qois_lineage = get_qois_lineage(childmemb, ense, scrd, alpm,phpm)
    push!(scrd.membscores, compute_membscore(qois_lineage, alpm, phpm))
    childgen = scrd.gen_by_memb[parentmemb] + 1
    push!(scrd.gen_by_memb,childgen)
    if length(scrd.membs_by_gen) < childgen
        push!(scrd.membs_by_gen, [childmemb])
    else
        push!(scrd.membs_by_gen[childgen], childmemb)
    end
    
    push!(scrd.membweights, childweight)
    if terminate(ense, scrd, alpm, phpm)
        for leafmemb = scrd.membs_by_gen[alpm.Ngen]
            qoi_lineage = get_qois_lineage(leafmemb, ense, scrd, alpm, phpm)
            push!(scrd.qoi_lineages, qoi_lineage)
        end
    end
end

function compute_plot_tailstats(
        ense::Ensemble, scrd::DiffusionMonteCarloScorecard{NFr}, alpm::DiffusionMonteCarloParams{NFr}, 
        ; 
        qoitarget_spec::Union{Nothing,Vector{NFr},Function},
        qoilabel::String, figlabel::String, statsfile::String, figfile::String, 
        tailstats_ref=nothing, recompute::Bool=true, replot::Bool=true, dtofds::Function=identity,
        labelinflation::Number=1,
    ) where NFr<:Real
    if recompute
        Nbran = length(scrd.branscrds)

        qoitarget = (
                     isnothing(qoitarget_spec) ? scrd.membscores : 
                     isa(qoitarget_spec, Vector{Vector{NFr}}) ? qoitarget_spec : 
                     isa(qoitarget_spec, Function) ? map(bran->qoitarget_spec(scrd.qoi_lineages[bran]), 1:Nbran) :
                     error()
                    )
        leafmembs = scrd.membs_by_gen[alpm.Ngen]
        leafpeaks = map(bran->maximum(filter(!isnan, qoitarget[bran])), 1:Nbran)
        leafweights = scrd.membweights[leafmembs]
        ccdfcond_emp_unweighted = CCDF_empirical(leafpeaks) 
        tailstats_DMC_unweighted = TailStatistics(scrd.returnperiod_base, NFr(alpm.horizon_pergen*alpm.Ngen), ccdfcond_emp_unweighted; use_poisson_approx=false)

        ccdfcond_emp = CCDF_empirical_fixedweights(leafpeaks, leafweights) # unweighted
        tailstats_DMC = TailStatistics(scrd.returnperiod_base, NFr(alpm.horizon_pergen*alpm.Ngen), ccdfcond_emp)

        cost_DMC = sum(memb->get_duration(memb, ense), 1:size(ense)) 
        jldopen(statsfile,"w") do f
            f["tailstats_DMC_unweighted"] = tailstats_DMC_unweighted
            f["tailstats_DMC"] = tailstats_DMC
            f["cost_DMC"] = cost_DMC
        end
    end
    if replot
        (
         tailstats_DMC_unweighted,
         tailstats_DMC,
         cost_DMC,
        ) = jldopen(statsfile,"r") do f
            (
             f["tailstats_DMC_unweighted"],
             f["tailstats_DMC"],
             f["cost_DMC"],
            )
        end

        fig = Figure(size=(550,300))
        lout = fig[1,1] = GridLayout()
        thmax = theme_ax(; labelinflation)
        ax = Axis(lout[1,1]; thmax..., xlabel="Return period", ylabel=qoilabel, ylabelrotation=0, xscale=log10, title=figlabel)

        scatterlines!(ax, dtofds.(tailstats_DMC.retpers), tailstats_DMC.ccdfcond.levels; color=:red, label=@sprintf("DMC\n%.1E",dtofds(cost_DMC)),markersize=1)
        #scatterlines!(ax, dtofds.(tailstats_DMC_unweighted.retpers), tailstats_DMC_unweighted.ccdfcond.levels; color=:purple, label="DMC\nunweighted",markersize=10)
        if !isnothing(tailstats_ref)
            scatterlines!(ax, dtofds.(tailstats_ref.retpers), tailstats_ref.ccdfcond.levels; color=:black, label="DS", linestyle=(:dash,:dense), markersize=1)
        end
        leg = Legend(lout[1,2], ax; theme_legend(; labelinflation)...)
        colsize!(lout, 1, Relative(3/4))
        save(figfile,fig)
    end
end

function plot_aggregate_tailstats(
        alpm::DiffusionMonteCarloParams{NFr},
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
        (; (kw=>f[string(kw)] for kw=[:tailstats_DMC_unweighted,:tailstats_DMC,:cost_DMC])...)
    end
    Nrun = length(statsfiles)
    zz = Resemble.unzipnt(map(get_tast, 1:Nrun))
    (;tailstats_DMC_unweighted,tailstats_DMC,cost_DMC,) = Resemble.unzipnt(map(get_tast, 1:Nrun))

    # Aggregate 

    fig = Figure(size=(450,300))
    lout = fig[1,1] = GridLayout()
    thmax = theme_ax(; labelinflation)
    ax = Axis(lout[1,1]; thmax..., xlabel="Return period", ylabel=qoilabel, ylabelrotation=0, xscale=log10, title=figlabel)
    for irun = 1:Nrun
        labelargs_DMC = irun==1 ? (; label=@sprintf("DMC\n%.1E",dtofds(mean(cost_DMC)))) :
        labelargs_DMC_unweighted = irun==1 ? (; label="DMC\nunweighted") : (;)
        scatterlines!(ax, dtofds.(tailstats_DMC[irun].retpers), tailstats_DMC[irun].ccdfcond.levels; color=:red, linewidth=0.25, labelargs_DMC..., markersize=1)
        #scatterlines!(ax, dtofds.(tailstats_DMC_unweighted[irun].retpers), tailstats_DMC_unweighted[irun].ccdfcond.levels; color=:purple, labelargs_DMC_unweighted..., markersize=1)
    end
    # TODO aggregate into a super-ensemble 
    levels_combined = sort(unique(reduce(vcat, (ts.ccdfcond.levels for ts=tailstats_DMC)))) #collect(range(minimum(levels_lo)+eps(NFr),maximum(levels_hi)-eps(NFr); length=60))
    levels_combined[end] -= eps(NFr)
    ccdfs_interp = map(ts->interp_ccdf(ts.ccdfcond, levels_combined), tailstats_DMC)
    ccdf_combined = CCDF(levels_combined, reduce(.+, map(c->c.excprobs./Nrun, ccdfs_interp)))
    returnperiod_base = minimum(tast->tast.retpers[1], tailstats_DMC)
    tailstats_combined = TailStatistics(returnperiod_base, returnperiod_base, ccdf_combined)
    lines!(ax, dtofds.(tailstats_combined.retpers), tailstats_combined.ccdfcond.levels; color=:red, label=@sprintf("%d×DMC mean\n%.1E", Nrun, dtofds(sum(cost_DMC))), linestyle=:solid, linewidth=2)
    if !isnothing(tailstats_ref)
        cost_DS = maximum(filter(isfinite,tailstats_ref.retpers))
        lines!(ax, dtofds.(tailstats_ref.retpers), tailstats_ref.ccdfcond.levels; color=:black, label=@sprintf("DS\n%.1E",dtofds(cost_DS)), linestyle=(:dash,:dense), )
    end
    leg = axislegend(ax; position=:rb, theme_legend(; labelinflation)...)
    save(figfile,fig)
end

#=
=#
