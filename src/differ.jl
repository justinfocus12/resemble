import Enzyme
import ForwardDiff
using JLD2: jldopen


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


# file-reading? 
#
function writemat(A::Matrix{NF}) where NF<:Real
    jldopen("A.jld2", "w") do f
        f["A"] = A
    end
end
function matmul_fromfile(x::Vector{NF}) where NF<:Real
    A = jldopen("A.jld2","r") do f
        return f["A"]
    end
    y = A*x
end
function matmul_notfromfile(x::Vector{NF}, A::Matrix{NF}) where NF<:Real
    y = A*x
end
function diftest_Ax()
    NF = Float64
    A = Matrix{NF}([1.0 -2.0; -2.0 1.0])
    writemat(A)
    dx1 = Vector{NF}([1.0, 0.0])
    dx2 = Vector{NF}([0.0, 1.0])
    try
        dy1,y = Enz.autodiff(Enz.ForwardWithPrimal, matmul_notfromfile, Enz.Duplicated(x,dx1), Enz.Const(A))
        println("--------------notfromfile----------- \n (y,dy1) = ")
        display(hcat(y,dy1))
    catch e
        showerror(stdout, e, catch_backtrace())
        println("---------------\nFAILED: matmul_notfromfile\n-----------------")
    end
    try
        dy1,y = Enz.autodiff(Enz.ForwardWithPrimal, matmul_fromfile, Enz.Duplicated(x,dx1))
        println("-----------fromfile---------- \n (y,dy1) = ")
        display(hcat(y,dy1))
    catch e
        showerror(stdout, e, catch_backtrace())
        println("---------------\nFAILED: matmul_fromfile\n-----------------")
    end
end

output = open("output.txt", "w") do io
    redirect_stdout(io) do
        diftest_Ax()
    end
end


    

