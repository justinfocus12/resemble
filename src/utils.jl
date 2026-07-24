# ----------- Type tricks -------------
const Ornt{T}=Union{T,Nothing}


# ---------- Printing and plotting --------
function supscr(k::Int64)
    sss_onedigit = ["⁰","¹","²","³","⁴","⁵","⁶","⁷","⁸","⁹"]
    kdigs = reverse(digits(abs(k)))
    ss = join([sss_onedigit[kd+1] for kd=kdigs])
    if k < 0
        ss = "⁻" * ss
    end
    return ss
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

function theme_ax()
    thmax = (;
             xlabelsize=10, ylabelsize=10, titlesize=12,
             xticklabelsize=8, yticklabelsize=8, 
             xlabelfont="Menlo", xticklabelfont="Menlo", ylabelfont="Menlo", yticklabelfont="Menlo", titlefont="Menlo",
             xgridvisible=false, ygridvisible=false,
            )
    return thmax
end
