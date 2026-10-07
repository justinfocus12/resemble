
struct CCDF{NFr<:Real}
    levels::Vector{NFr}
    excprobs::Vector{NFr}
end

function CCDF_empirical(
        xs::AbstractVector{NFr}
        ; 
        xlo::Ornt{NFr}=nothing, xhi::Ornt{NFr}=nothing,
        Nbin::Ornt{Int64}=nothing,
    ) where NFr<:Real
    N = length(xs)
    order = sortperm(xs)
    xso = xs[order]
    xsou = unique(xs[order])
    Nsou = length(xsou)
    if isnothing(xlo); xlo = xsou[1]-5*eps(NFr); end
    if isnothing(xhi); xhi = xsou[Nsou]+5*eps(NFr); end
    if isnothing(Nbin)
        levels = vcat(xlo, (xsou[1:max(1,Nsou-1)].+xsou[min(Nsou,2):Nsou])./2, xhi)
    else
        # divide the xs as evenly as possible among bins 
        levels = collect(range(xlo, xhi; length=Nbin+1))
    end
    Nlev = length(levels)
    excprobs = zeros(NFr, Nlev)
    Nxgt = N
    for ilev = 1:Nlev
        Nxgt -= searchsortedfirst(xso[N-Nxgt+1:N], levels[ilev])-1
        excprobs[ilev] = Nxgt/N
    end
    return CCDF(levels,excprobs)
end

function CCDF_empirical(xs::AbstractVector{NFr}, weights::AbstractVector{NFr}) where NFr<:Real
    @assert maximum(ws) > minimum(ws) >= 0
    N = length(xs)
    order = sortperm(xs)
    rank = sortperm(order)
    return_levels = xs[order]
    weight_leq = cumsum(ws[order])
    weight_geq = 1 .- weight_leq./weight_leq[end]
    excprobs = vcat((weight_geq[1:end-1].+weight_geq[2:end])./2, weight_geq[end]/2)
    return CCDF(return_levels,excprobs)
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

function find_peaks_over_threshold(xs::Vector{NFr}, u::NFr, mingap::Int64) where NFr<:Real
    ivbegs = Int64[] # start of valleys
    ivends = Int64[] # ends of valleys

    N = length(xs)
    
    ivbeg = 0
    ivend = 0
    while ivend < N
        ivbeg = ivend + something(findfirst(<=(u), @view(xs[ivend+1:N])), N-ivend)
        ivend = ivbeg + something(findfirst(>(u), @view(xs[ivbeg+1:N])), N-ivbeg)
        if ivbeg + mingap <= ivend <= N
            push!(ivbegs, ivbeg)
            push!(ivends, ivend)
        end
    end

    Npeak = length(ivbegs)-1

    xspeak = zeros(NFr, Npeak)
    itspeak = zeros(Int64, Npeak)
    for ipeak = 1:Npeak
        itspeak[ipeak] = ivends[ipeak]-1 + argmax(xs[ivends[ipeak]:ivbegs[ipeak+1]-1])
        xspeak[ipeak] = xs[itspeak[ipeak]]
    end

    return xspeak,itspeak
end


struct TailStatistics{NFr<:Real}
    tailprob::NFr # probability of being in the tail in the first place. For a threshold exceedance model, this is the unconditional CCDF evaluated at the threshold. For a block maximum model, this is 1/blocksize
    ccdfcond::CCDF{NFr} # first entry should be 1 
    retpers::Vector{NFr} 
end
function TailStatistics(tailprob::NFr, ccdfcond::CCDF{NFr}) where NFr<:Real
    retpers = fill(NFr(1), length(ccdfcond.levels))
    idx = findall(ccdfcond.excprobs .< 1)
    retpers[idx] .= -(1/tailprob) ./ log.(1 .- ccdfcond.excprobs[idx])
    return TailStatistics(tailprob, ccdfcond, retpers)
end
function TailStatistics(; levels::Vector{NFr}, blocksize::Int64, loc_gev::NFr, scale_gev::NFr, shape_gev::NFr) where NFr<:Real
    Nlev = length(levels)
    zs = (levels .- loc_gev)./scale_gev
    ws = max.(1 .+ shape_gev.*zs, 0)
    excprobs = fill(NFr(1), Nlev)
    if abs(shape_gev) > 5*eps(NFr)
        excprobs .= 1 .- exp.(-ws.^(-1/shape_gev))
    else
        excprobs .= 1 .- exp.(-exp.(-zs))
    end
    ccdfcond = CCDF(levels, excprobs)
    return TailStatistics(1/blocksize, ccdfcond)
end
function TailStatistics(; levels::Vector{NFr}, excprob_threshold::NFr, threshold::NFr, scale_gpd::NFr, shape_gpd::NFr) where NFr<:Real
    Nlev = length(levels)
    zs = max.((levels .- threshold)./scale_gpd, 0)
    ws = 1 .+ shape_gev.*zs
    excprobs = fill(NFr(1), Nlev)
    if abs(shape_gev) > 5*eps(NFr)
        excprobs .= ws.^(-1/shape_gpd)
    else
        excprobs .= exp.(-zs)
    end
    ccdfcond = CCDF(levels, excprobs)
    return TailStatistics(excprob_threshold, ccdfcond)
end
    

function estimate_probability_evt(qoisnaps::Vector{NFr}, blocksize::Int64) where NFr<:Real

    ccdf_all_emp = CCF_empirical(qoisnaps; Nbin=120)
    tast_all_emp = TailStatistics(NFr(1), ccdf_all_emp)

    # GEV analysis
    Nblocks = div(length(qoisnaps), blocksize)
    block_maxima = maximum(reshape(qoisnaps[1:(Nblocks*blocksize)], (blocksize,Nblocks)); dims=1)[1,:]
    ccdf_bmx_emp = CCDF_empirical(block_maxima; Nbin=60)
    tast_bmx_emp = TailStatistics(; 1/blocksize, ccdf_bmx_emp)
    gevmodel = Ext.gevfitpwm(block_maxima)
    shape_gev,loc_gev,scale_gev = Ext.shape(gevmodel)[1], Ext.location(gevmodel)[1], Ext.scale(gevmodel)[1]
    tast_bmx_gev = TailStatistics(; levels=ccdf_bmx_emp.levels, blocksize, loc_gev, scale_gev, shape_gev)

    # GPD analysis
    i_lev_thresh = searchsortedfirst(ccdf_all_emp.excprobs, 1/10; rev=true)
    loc_gpd = ccdf_all_emp.levels[i_lev_thresh] 
    excprob_threshold = ccdf_all_emp.excprobs[i_lev_thresh]
    qoispeak,itspeak = Resemble.find_peaks_over_threshold(qoisnaps,loc_gpd,blocksize)
    ccdf_pot_emp = CCDF_empirical(qoispeak, Nbin=60)
    gpmodel = Ext.gpfit(qoispeak .- loc_gpd)
    scale_gpd,shape_gpe = Ext.scale(gpmodel)[],Ext.shape(gpmodel)[]
    tast_pot_emp = TailStatistics(; levels=ccdf_pot_emp.levels, excprob_threshold, threshold=loc_gpd, scale_gpd, shape_gpd)

    return (; 
            tast_all_emp,
            tast_bmx_emp,
            tast_bmx_gev,
            tast_pot_emp,
            tast_pot_gpd,
           )
end

