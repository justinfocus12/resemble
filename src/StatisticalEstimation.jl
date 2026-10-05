
struct CCDF{NFr<:Real}
    levels::Vector{NFr}
    excprobs::Vector{NFr}
end

function CCDF_empirical(xs::AbstractVector{NFr}) where NFr<:Real
    N = length(xs)
    if maximum(xs) - minimum(xs) < 10*eps(NFr)
        return CCDF(mean(xs) .+ 5*eps(NFr).*(-1,0,1), NFr[1.0,0.5,0.0])
    end
    order = sortperm(xs)
    rank = sortperm(order)
    return_levels = unique(xs[order])
    excprobs = (range(N, 1; step=-1) .- 1//2)./N .|> NFr
    return CCDF(return_levels,excprobs)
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
