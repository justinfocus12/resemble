function smalldifftest()
    xs = collect(range(0,2pi; length=33))
    u = sin.(xs) .+ sin.(3 .* xs)
    wn = 3
    kmax = 16
    ix = argmin(abs.(xs .- pi))
    f = dphi->uatxattfun(dphi,u,wn,kmax,ix)

    p = 0.1
    dp = 0.001
    du_dp_ad = ForwardDiff.derivative(f, p)
    du_dp_fd = (f(p+dp)-f(p-dp))/(2*dp)
    println("du_dp_ad = $(du_dp_ad), du_dp_fd = $(du_dp_fd)")
    return u, du_dp_ad, du_dp_fd
end


function mutfun(x,u,mutate=false)
    println("u' = ")
    display(u')
    if mutate
        v = u |> copy
        v .+= 72*x
        return v[3]
    else
        return u[3] + 72*x
    end
end

function muttest(mutate::Bool)
    u = collect(Real, range(0, 1; length=5))
    f = x->mutfun(x,u,mutate)
    z = Real(3.7)
    dz = Real(0.001)
    fofz = f(z)
    println("fofz = $(fofz)")
    dffd = (f(z+dz)-f(z-dz))/(2*dz)
    println("dffd = $(dffd)")
    dfad_ForwardDiff = ForwardDiff.derivative(f, z)
    println("f = $(fofz), dffd = $(dffd), dfad_ForwardDiff = $(dfad_ForwardDiff))")
    #dfad_Enzyme,f_Enzyme = autodiff(ForwardWithPrimal, Const(f), Duplicated(z,1.0))
    #println("dfad_Enzyme = $(dfad_Enzyme), f_Enzyme = $(f_Enzyme)")
end

