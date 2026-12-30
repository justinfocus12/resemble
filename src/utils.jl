using Statistics: mean, median, quantile 
import Extremes as Ext 
import QuasiMonteCarlo as QMC

# ----------- Type tricks -------------
const Ornt{T}=Union{T,Nothing}

function mapnt(func::Function, nt::NamedTuple{Ks,T}) where {Ks,T}
    return (; (K=>func(nt[K]) for K=Ks)...)
end
function subsetnt(nt::NamedTuple{Ks,T}, keysubset::NTuple{N,Symbol}) where {Ks,T,N}
    ntss = (; (k=>nt[k] for k=keysubset)...)
    return ntss
end
function ntfromdict(d::Dict{Symbol,T}) where T
    return (; (k=>d[k] for k=keys(d))...)
end
function ntfromdict(d::Dict{String,T}) where T
    return (; (Symbol(k)=>d[k] for k=keys(d))...)
end

function unzipnt(v) # v is a collection (vector or tuple) of NamedTuples, allwith the same fields 
    return (; (
               K=>collect(
                          map(
                              ibl->v[ibl][K], 
                              1:length(v)
                             )
                         ) 
               for K=keys(v[1])
              )...
           )
end

# ------ Concatenating quantities of interest -----
function rollsum(xs::Vector{T}, w::Int64) where T<:Number
    N = length(xs)
    ys = zeros(T, N)
    ys[1:w] = cumsum(xs[1:w])
    for i = w+1:N
        ys[i] = ys[i-1] + xs[i] - xs[i-w]
    end
    return ys
end
function vcatclip(R1::Vector{NF}, R2::Vector{NF}) where NF
    if R1[end] != R2[1]
        error("Endpoints don't match: $(R1[end])!=$(R2[1])")
    end
    return vcat(R1, R2[2:end])
end

function catclip(U1::Array{NF,ndim}, U2::Array{NF,ndim}; dim::Ornt{Int64}=nothing) where {NF, ndim}
    dim = something(dim,ndims(U1))
    return cat(U1, selectdim(U2, dim, 2:size(U2,dim)); dims=dim)
end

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
    return QMC.sample(Npoint+1, zeros(NFr,Ndim), ones(NFr,Ndim), QMC.LatticeRuleSample())[:,2:end] .- 1//2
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

function Base.:*(s1::Symbol, s2::Union{String,Symbol})
    return Symbol(String(s1)*String(s2))
end

function subscr(k::Int64)
    sss_onedigit = ["₀","₁","₂","₃","₄","₅","₆","₇","₈","₉"]
    kdigs = reverse(digits(abs(k)))
    ss = join([sss_onedigit[kd+1] for kd=kdigs])
    if k < 0
        ss = "₋" * ss
    end
    return ss
end

function theme_legend(; labelinflation=1.0)
    thmleg = (;
              titlesize=12*labelinflation, labelsize=10*labelinflation,
              labelfont="Menlo", titlefont="Menlo",
              framevisible=false,
             )
    return thmleg
end

function theme_label()
    thmlab = (;
              fontsize=12, halign=:center, font="Menlo",
             )
    return thmlab
end

function theme_ax(; labelinflation=1.0)
    thmax = (;
             xlabelsize=10*labelinflation, ylabelsize=10*labelinflation, titlesize=12*labelinflation,
             xticklabelsize=8*labelinflation, yticklabelsize=8*labelinflation, 
             xlabelfont="Menlo", xticklabelfont="Menlo", ylabelfont="Menlo", yticklabelfont="Menlo", titlefont="Menlo",
             xgridvisible=false, ygridvisible=false,
            )
    return thmax
end
