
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
        levels = collect(range(xlo, xhi; length=Nbin))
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



