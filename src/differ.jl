import Enzyme
import ForwardDiff

function mutfun(x,u,mutate=false)
    println("u' = ")
    display(u')
    if mutate
        v = u #|> copy
        v .+= 72*x
        return v[3]
    else
        return u[3] + 72*x
    end
end

function fnomut(x::NF) where NF<:Real
    u = collect(NF, range(0,1;length=5))
    return u[3]*x
end

function fmut(x::NF) where NF<:Real
    u = collect(NF, range(0,1;length=5))
    u .*= x
    return u[3]
end

function gnomut(x::NF, u::Vector{NF}) where NF<:Real
    return u[3]*x
end

function gmut(x::NF, u::Vector{NF}) where NF<:Real
    u .*= x
    return u[3]
end

function diftest_u(mut::Bool)
    x = Float64(4.0)
    g = mut ? gmut : gnomut
    u = collect(Float64, range(0,1;length=5))
    try
        dgad_FD = ForwardDiff.derivative(z->g(z,u), x)
        println("dgad_FD = $(dgad_FD))")
    catch
        println("--------\nForwardDiff did not work\n-----------")
    end

    #u = collect(Float64, range(0,1;length=5))
    try
        dgad_EZ,g_EZ = Enzyme.autodiff(Enzyme.ForwardWithPrimal, g, Enzyme.Duplicated(x,1.0), Enzyme.Const(u))
        println("dgad_EZ = $(dgad_EZ), g_EZ = $(g_EZ)")
    catch
        println("---------\nEnzyme did not work\n------------")
    end
end

function diftest(mut::Bool)
    x = Float64(4.0)
    f = mut ? fmut : fnomut
    fofx = f(x)
    println("f(x) = $(fofx)")
    try
        dfad_FD = ForwardDiff.derivative(f, x)
        println("dfad_FD = $(dfad_FD))")
    catch
        println("--------\nForwardDiff did not work\n-----------")
    end

    try
        dfad_EZ,f_EZ = Enzyme.autodiff(Enzyme.ForwardWithPrimal, f, Enzyme.Duplicated(x,1.0))
        println("dfad_EZ = $(dfad_EZ), f_EZ = $(f_EZ)")
    catch
        println("---------\nEnzyme did not work\n------------")
    end
end

