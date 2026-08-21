using Statistics: mean, median, quantile 
import Extremes as Ext 
import QuasiMonteCarlo as QMC

# ----------- Type tricks -------------
const Ornt{T}=Union{T,Nothing}

# ------ Statistics and probability --------
function nanmax(xs::AbstractArray)
    return maximum(filter(!isnan, xs))
end
function nanmin(xs::AbstractArray)
    return minimum(filter(!isnan, xs))
end
function nanmean(xs::AbstractArray)
    return mean(filter(!isnan, xs))
end
function lattice_rule_seq(NFr::Type{<:Real}, Npoint::Int64, Ndim::Int64)
    return QMC.sample(Npoint, zeros(NFr,Ndim), ones(NFr,Ndim), QMC.LatticeRuleSample())
end

function van_der_corput(n::Int64)
    # Return only the nth term 
    # j
    # n                     # of bits needed
    # ---------------------------------------
    # 1                     1
    # 2-3                   2
    # 4-7                   3
    # 8-15                  4
    # ...                   ...
    # 2^(k-1) - (2^k)-1     k
    bit_depth = 1 + floor(Int64, log2(n))
    k = n - (2^(bit_depth-1)-1)
    return (2*k-1) // (2^bit_depth)
end
function van_der_corput_seq(NF::Type{<:Real}, N)
    # Generate the first N points of the van der corput sequence 
    max_bit_length = floor(Int, 1+log2(N))
    xs = zeros(NF, N)
    n = 2
    for bit_length = 1:max_bit_length
        for k = 1:(2^(bit_length-1))
            if n <= N
                xs[n] = (2*k-1)//(2^bit_length)
            end
            n += 1
        end
    end
    return xs
end

function empirical_ccdf(xs::AbstractVector{NFr}) where NFr<:Real
    N = length(xs)
    order = sortperm(xs)
    rank = sortperm(order)
    return_levels = xs[order]
    ccdf_values = (range(N, 1; step=-1) .- 1//2).//N
    return return_levels,ccdf_values
end

function return_period_from_exceedance_probability(exc_prob::Real, time_horizon::Real)
    return -time_horizon / log(1 - exc_prob)
end


# ---------- Printing and plotting --------
function padbounds(lo, hi, alpha=0.05)
    mid = (lo+hi)/2
    lopad = (1+alpha)*lo-alpha*mid
    hipad = (1+alpha)*hi-alpha*mid
    return lopad,hipad
end
function padbounds(xs::Vector{<:Real}, alpha=0.05)
    return padbounds(extrema(xs)..., alpha)
end
function supscr(k::Int64)
    sss_onedigit = ["⁰","¹","²","³","⁴","⁵","⁶","⁷","⁸","⁹"]
    kdigs = reverse(digits(abs(k)))
    ss = join([sss_onedigit[kd+1] for kd=kdigs])
    if k < 0
        ss = "⁻" * ss
    end
    return ss
end

function dot2p(s)
    return replace(s,"."=>"p")
end

function subscr(k::Int64)
    sss_onedigit = ["₀","₁","₂","₃","₄","₅","₆","₇","₈","₉"]
    kdigs = reverse(digits(abs(k)))
    ss = join([sss_onedigit[kd+1] for kd=kdigs])
    if k < 0
        ss = "⁻" * ss
    end
    return ss
end

function theme_legend()
    thmleg = (;
              titlesize=12, labelsize=10,
              labelfont="Menlo", titlefont="Menlo",
              framevisible=false,
             )
    return thmleg
end

function theme_ax()
    thmax = (;
             xlabelsize=10, ylabelsize=10, titlesize=12,
             xticklabelsize=8, yticklabelsize=8, 
             xlabelfont="Menlo", xticklabelfont="Menlo", ylabelfont="Menlo", yticklabelfont="Menlo", titlefont="Menlo",
             xgridvisible=false, ygridvisible=false,
            )
    return thmax
end
