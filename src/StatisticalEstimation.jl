Base.@kwdef struct GEVParams{NFr<:Real} 
    location::NFr
    scale::NFr
    shape::NFr
end
Base.@kwdef struct GPDParams{NFr<:Real}
    threshold::NFr
    scale::NFr
    shape::NFr
end 

function slug(gpdpar::GPDParams{NFr}) where NFr<:Real
    return @sprintf("(%.1E,%.1E,%.1E)", gpdpar.threshold, gpdpar.scale, gpdpar.shape)
end
function slug(gevpar::GEVParams{NFr}) where NFr<:Real
    return @sprintf("(%.1E,%.1E,%.1E)", gevpar.location, gevpar.scale, gevpar.shape)
end

struct CCDF{NFr<:Real}
    levels::Vector{NFr}
    excprobs::Vector{NFr}
end
function CCDF_empty(NFr::Type{<:Real})
    return CCDF{NFr}(NFr[], NFr[])
end

function CCDF_empirical(
        xs::AbstractVector{NFr}
        ; 
        xlo::Ornt{NFr}=nothing, xhi::Ornt{NFr}=nothing,
        Nbin::Ornt{Int64}=nothing,
        levels::Ornt{AbstractVector{NFr}}=nothing,
    ) where NFr<:Real
    N = length(xs)
    order = sortperm(xs)
    xso = xs[order]
    xsou = unique(xs[order])
    if isnothing(levels)
        if isnothing(xlo); xlo = xsou[1]-5*eps(NFr); end
        if isnothing(xhi); xhi = xsou[end]+5*eps(NFr); end
        xsou = filter(x->xlo<x<xhi, xsou)
        Nsou = length(xsou)
        if isnothing(Nbin)
            levels = vcat(xlo, (xsou[1:max(1,Nsou-1)].+xsou[min(Nsou,2):Nsou])./2, xhi)
        else
            # divide the xs as evenly as possible among bins 
            @infiltrate Nbin==2
            mid_levels = xsou[unique(round.(Int64, range(1, Nsou; length=Nbin-1)))]
            levels = unique(vcat(xlo, mid_levels, xhi))
        end
    end
    Nlev = length(levels)
    excprobs = zeros(NFr, Nlev)
    Nxgt = N
    for ilev = 1:Nlev
        Nxgt -= searchsortedfirst(xso[N-Nxgt+1:N], levels[ilev])-1
        excprobs[ilev] = Nxgt/N
    end
    @infiltrate !all(<=(0), diff(excprobs))
    @infiltrate eltype(levels)!==NFr
    return CCDF(levels,excprobs)
end

function interp_ccdf(ccdf::CCDF{NFr}, target_levels::Vector{NFr}) where NFr<:Real
    us = ccdf.levels
    Nu = length(us)
    vs = target_levels
    Nv = length(vs)
    ps = ccdf.excprobs
    qs = zeros(NFr, Nv)
    ivstart = something(findfirst(>(us[1]), vs), Nv+1)
    if ivstart > 1
        qs[1:ivstart-1] .= (1 + ps[1])/2
    end
    ivend = something(findlast(<(us[end]), vs), 0)
    if ivend < Nv
        qs[ivend+1:Nv] .= ps[end]/2
    end
    for iv = ivstart:1:ivend-1
        iulo = findlast(<(vs[iv]), us)
        @infiltrate isnothing(iulo) 
        iuhi = iulo + 1
        distlo = vs[iv] - us[iulo]
        disthi = us[iuhi] - vs[iv]
        qs[iv] = (disthi * ps[iulo] + distlo * ps[iuhi])/(distlo + disthi)
    end
    if ivend <= Nv
        qs[ivend:Nv] .= ps[end]/2
    end
    return CCDF(vs,qs)
end




function combine_ccdfs(ccdf1::CCDF{NFr}, ccdf2::CCDF{NFr}; weight1=1.0, weight2=1.0, normalize=true) where NFr<:Real
    normalizer = NFr(normalize ? weight1+weight2 : 1)
    levels1,levels2 = getfield.((ccdf1,ccdf2), :levels)
    probs1,probs2 = getfield.((ccdf1,ccdf2), :excprobs)
    levelsmid = NFr.(collect(range(max(levels1[1],levels2[1]), min(levels1[end],levels2[end]); length=60)))
    levelslo = filter(<(levelsmid[1]), levels1[1]<levels2[1] ? levels1 : levels2)
    levelshi = filter(>(levelsmid[end]), levels1[end]>levels2[end] ? levels1 : levels2)
    levels = vcat(levelslo,levelsmid,levelshi)
    ccdf1_interp,ccdf2_interp = interp_ccdf.((ccdf1,ccdf2),Ref(levels))
    if levels1[1] < levelsmid[1]
        Nlo = sum(<(levelsmid[1]),levels1)
        ccdf1_interp.excprobs[1:Nlo] .= clamp.(ccdf1.excprobs[1:Nlo], ccdf1_interp.excprobs[Nlo+1],1)
    else
        Nlo = sum(<(levelsmid[1]),levels2)
        ccdf2_interp.excprobs[1:Nlo] .= clamp.(ccdf2.excprobs[1:Nlo], ccdf2_interp.excprobs[Nlo+1],1)
    end
    if levels1[end] > levelsmid[end]
        Nhi = sum(>(levelsmid[end]),levels1)
        ccdf1_interp.excprobs[end-Nhi+1:end] .= clamp.(ccdf1.excprobs[end-Nhi+1:end], 0, ccdf1_interp.excprobs[end-Nhi])
    else
        Nhi = sum(>(levelsmid[end]),levels2)
        ccdf2_interp.excprobs[end-Nhi+1:end] .= clamp.(ccdf2.excprobs[end-Nhi+1:end], 0, ccdf2_interp.excprobs[end-Nhi])
    end
    ccdf_combined = CCDF(
                         levels,
                         NFr.(weight1.*ccdf1_interp.excprobs .+ weight2.*ccdf2_interp.excprobs) ./ normalizer
                        )
    for i=2:length(levels)
        ccdf_combined.excprobs[i] = min(ccdf_combined.excprobs[i-1], ccdf_combined.excprobs[i])
    end
    @assert all(isfinite, ccdf_combined.excprobs)
    @infiltrate !all(<=(0), diff(ccdf_combined.excprobs))

    return ccdf_combined
end

function CCDF_with_errbars_grouped(xss::Vector{Vector{NFr}}) where NFr<:Real
    Ngroups = length(xss)
    ccdf_agg = CCDF_empirical(reduce(vcat, xss))
    levels = ccdf_agg.levels
    ccdfs = map(xs->CCDF_empirical_fixedlevels(xs, levels), xss)
    Nlev = length(levels)
    rng = Random.MersenneTwister(1930381)
    Nboot = 1000
    ccdf_excprobs_boot = zeros(NFr, (Nboot,Nlev))
    for ib = 1:Nboot
        subset = Random.rand(rng, 1:Ngroups, Ngroups)
        ccdf_excprobs_boot[ib,:] .= sum(.+, [ccdfs[g].excprobs for g=subset])./length(subset)
    end
    # Get quantiles 
    confint = 0.95
    (
     plo,pmid,phi
    ) = map(
            q->mapslices(
                         p->NFr(quantile(p,q)), ccdf_excprobs_boot; dims=1
                        )[1,:], 
            0.5 .+ [-confint/2,0,confint/2]
           )
    ccdf_lo,ccdf_mid,ccdf_hi = map(p->CCDF(ccdf_agg.levels, p), [plo,pmid,phi])
    return ccdf_agg,ccdf_mid,ccdf_lo,ccdf_hi
end

function CCDF_with_errbars(xs::AbstractVector{NFr}) where NFr<:Real
    Nx = length(xs)
    ccdf_agg = CCDF_empirical(xs)
    levels = ccdf_agg.levels
    Nlev = length(levels)
    rng = Random.MersenneTwister(1930381)
    Nboot = 1000
    ccdf_excprobs_boot = zeros(NFr, (Nboot,Nlev))
    for ib = 1:Nboot
        subset = Random.rand(rng, 1:Nx, Nx)
        ccdf_subset = CCDF_empirical_fixedlevels(xs[subset], levels)
        ccdf_excprobs_boot[ib,:] .= ccdf_subset.excprobs
    end
    # Get quantiles 
    confint = 0.5
    (
     ccdflo,ccdfmid,ccdfhi
    ) = map(
            q->mapslices(
                         p->NFr(quantile(p,q), ccdf_excprobs_boot; dims=1)
                        )[1,:], 
            0.5 .+ [-confint/2,0,confint/2]
           )
            
    #ccdf_lo,ccdf_mid,ccdf_hi = (CCDF_empirical_fixedlevels(p, levels) for p=(plo,pmid,phi))
    @infiltrate
    return ccdf_agg,ccdf_mid,ccdf_lo,ccdf_hi
end

function CCDF_empirical_fixedlevels(xs::AbstractVector{NFr}, levels::Vector{NFr}) where NFr<:Real
    excprobs = mean(xs .> levels'; dims=1)[1,:] .|> NFr
    return CCDF{NFr}(levels,excprobs)
end


function CCDF_empirical_fixedweights(xs::AbstractVector{NFr}, ws::AbstractVector{NFr}; xlo::Ornt{NFr}=nothing, xhi::Ornt{NFr}=nothing, levels::Ornt{Vector{NFr}}=nothing, Nbin::Ornt{Int64}=nothing) where NFr<:Real
    @assert (minimum(ws) >= 0) && (maximum(ws) > 0)
    N = length(xs)
    order = sortperm(xs)
    rank = sortperm(order)

    xso = xs[order]
    xsou = unique(xs[order])
    if isnothing(levels)
        if isnothing(xlo); xlo = xsou[1]-5*eps(NFr); end
        if isnothing(xhi); xhi = xsou[end]+5*eps(NFr); end
        xsou = filter(x->xlo<x<xhi, xsou)
        Nsou = length(xsou)
        if isnothing(Nbin)
            levels = vcat(xlo, (xsou[1:max(1,Nsou-1)].+xsou[min(Nsou,2):Nsou])./2, xhi)
        else
            # divide the xs as evenly as possible among bins 
            @infiltrate Nbin==2
            mid_levels = xsou[unique(round.(Int64, range(1, Nsou; length=Nbin-1)))]
            levels = unique(vcat(xlo, mid_levels, xhi))
        end
    end
    Nlev = length(levels)
    excprobs = zeros(NFr, Nlev)
    wscumsum = cumsum(ws[order])
    weight_lt = vcat(0,wscumsum[1:end-1])
    weight_geq = 1 .- weight_lt./wscumsum[end]
    Nxgt = N
    for ilev = 1:Nlev
        Nxgt = sum(>(levels[ilev]), xso)
        excprobs[ilev] = Nxgt>0 ? weight_geq[N-Nxgt+1] : 0 #Nxgt/N
    end
    @infiltrate !all(<=(0), diff(excprobs))
    @infiltrate eltype(levels)!==NFr


    return CCDF(levels,excprobs)
end

function CCDF_empirical(xs::AbstractVector{NFr}, Nbin::Int64) where NFr<:Real
    xmin,xmax = extrema(xs)
    xpad = max(10*eps(NFr), (xmax-xmin)/Nbin * 0.05)
    levels = collect(range(xmin-xpad, xmax+xpad; length=Nbin+1))
    excprobs = mean(xs .> levels'; dims=1)[1,:]
    return CCDF{NFr}(levels,excprobs)
end

function pdf_from_ccdf(ccdf::CCDF{NFr}) where NFr<:Real
    return -diff(ccdf.excprobs)./diff(ccdf.levels)
end


function return_period_from_exceedance_probability(exc_prob::Real, time_horizon::Real)
    return -time_horizon / log(1 - exc_prob)
end

function find_peaks_over_threshold(xs::AbstractVector{NFr}, u::NFr, pregap::Int64, postgap::Int64) where NFr<:Real
    peakstarts = Int64[] 
    peakstops = Int64[] 

    N = length(xs)
    Npeak = 0
    
    peakstart = 0
    peakstop = 0
    while Npeak < 1000 && peakstop < N-1
        peakstart = peakstop + pregap + something(findfirst(>(u), @view(xs[peakstop+pregap+1:N])), N-(peakstart+pregap+1))
        peakstop = peakstart + something(findfirst(<=(u), @view(xs[peakstart:N])), N-peakstart)
        peakstop = min(N, peakstop+postgap)
        if peakstop>peakstart && xs[peakstart]>u
            push!(peakstarts,peakstart)
            push!(peakstops,peakstop)
            Npeak += 1
        end
    end

    Npeak = length(peakstarts)-1
    println("Npeak = $(Npeak)")

    xspeak = zeros(NFr, Npeak)
    itspeak = zeros(Int64, Npeak)
    for ipeak = 1:Npeak
        itspeak[ipeak] = peakstarts[ipeak]-1 + argmax(xs[peakstarts[ipeak]:peakstops[ipeak]-1])
        xspeak[ipeak] = xs[itspeak[ipeak]]
    end

    @show minimum(diff(itspeak)), pregap, postgap
    #@infiltrate minimum(diff(itspeak)) < pregap+postgap

    return xspeak,itspeak
end


struct TailStatistics{NFr<:Real}
    ccdfcond::CCDF{NFr} # first entry should be 1 
    retpers::Vector{NFr} 
end
function TailStatistics(baseline_return_period::NFr, time_horizon::NFr, ccdfcond_per_time_horizon::CCDF{NFr}; use_poisson_approx=false) where NFr<:Real
    retpers = fill(NFr(NaN), length(ccdfcond_per_time_horizon.levels))
    retpers[1] = use_poisson_approx ? time_horizon : baseline_return_period
    idx = 1 .+ findall(ccdfcond_per_time_horizon.excprobs[2:end] .> 0)
    if use_poisson_approx
        retpers[idx] .= -time_horizon ./ log1p.(-ccdfcond_per_time_horizon.excprobs[idx])
    else
        retpers[idx] .= baseline_return_period ./ ccdfcond_per_time_horizon.excprobs[idx]
    end
    return TailStatistics(ccdfcond_per_time_horizon, retpers)
end
function TailStatistics(gevpar::GEVParams, blocksize::Int64, levels::Vector{NFr}) where NFr<:Real
    @unpack location,scale,shape = gevpar
    Nlev = length(levels)
    zs = (levels .- location)./scale
    ws = max.(1 .+ shape.*zs, 0)
    excprobs = fill(NFr(1), Nlev)
    if abs(shape) > 5*eps(NFr)
        excprobs .= 1 .- exp.(-ws.^(-1/shape))
    else
        excprobs .= 1 .- exp.(-exp.(-zs))
    end
    ccdfcond = CCDF(levels, excprobs)
    return TailStatistics(NFr(blocksize), NFr(blocksize), ccdfcond)
end
function TailStatistics(gpdpar::GPDParams, threshold_return_period::NFr, levels::Vector{NFr}) where NFr<:Real
    @unpack threshold,scale,shape = gpdpar
    Nlev = length(levels)
    zs = max.((levels .- threshold)./scale, 0)
    ws = max.(1 .+ shape.*zs, 0)
    excprobs = fill(NFr(1), Nlev)
    if abs(shape) > 5*eps(NFr)
        excprobs .= ws.^(-1/shape)
    else
        excprobs .= exp.(-zs)
    end
    ccdfcond = CCDF(levels, excprobs)
    return TailStatistics(threshold_return_period, threshold_return_period, ccdfcond)
end
    

function estimate_tailstats_evt(qoisnaps::Vector{NFr}, blocksize::Int64, ; Nboot=100) where NFr<:Real

    ccdf_all_emp = CCDF_empirical(filter(>(-Inf), qoisnaps); Nbin=min(257,length(qoisnaps))) # Nbin=60)
    tast_all_emp = TailStatistics(NFr(1), NFr(1), ccdf_all_emp)

    # GEV analysis
    Nblocks = div(length(qoisnaps), blocksize)
    # TODO UQ by bootstrap
    block_maxima = maximum(reshape(qoisnaps[1:(Nblocks*blocksize)], (blocksize,Nblocks)); dims=1)[1,:]
    ccdf_bmx_emp = CCDF_empirical(block_maxima; Nbin=min(257,length(qoisnaps))) # Nbin=60)
    tast_bmx_emp = TailStatistics(NFr(blocksize), NFr(blocksize), ccdf_bmx_emp)
    gevmodel = Ext.gevfitpwm(block_maxima)
    gevpar = GEVParams(; location=NFr(Ext.location(gevmodel)[]), scale=NFr(Ext.scale(gevmodel)[]), shape=NFr(Ext.shape(gevmodel)[]))
    tast_bmx_gev = TailStatistics(gevpar, blocksize, ccdf_bmx_emp.levels)

    # GPD analysis
    threshold = NFr(quantile(qoisnaps, 1-1/blocksize)) #1-threshold_cquantile)
    qoispeak,itspeak = Resemble.find_peaks_over_threshold(qoisnaps,threshold,div(blocksize,2),div(blocksize,2))
    @show threshold,length(itspeak)
    @infiltrate length(itspeak)<=5
    threshold_return_period = mean(diff(itspeak))
    ccdf_pot_emp = CCDF_empirical(qoispeak; xlo=threshold, Nbin=min(257, length(qoispeak)))
    @infiltrate any(<=(0), diff(ccdf_pot_emp.levels))
    tast_pot_emp = TailStatistics(NFr(threshold_return_period), NFr(threshold_return_period), ccdf_pot_emp)
    @infiltrate any(<=(threshold), qoispeak)
    gpmodel = try
        Ext.gpfit(qoispeak .- threshold)
    catch err
        Ext.gpfitpwm(qoispeak .- threshold)
    end

    @infiltrate !all(isfinite.(gpmodel.θ̂))
    try
        @show Ext.shape(gpmodel)[]
    catch err
        @infiltrate 
    end
    gpdpar = GPDParams(; threshold, scale=NFr(Ext.scale(gpmodel)[]), shape=NFr(Ext.shape(gpmodel)[]))
    tast_pot_gpd = TailStatistics(gpdpar, NFr(threshold_return_period), ccdf_pot_emp.levels)

    # TODO uncertainty quantification 

    return (; 
            tast_all_emp,
            tast_bmx_emp,
            tast_bmx_gev,
            gevpar,
            tast_pot_emp,
            tast_pot_gpd,
            gpdpar,
           )
end

