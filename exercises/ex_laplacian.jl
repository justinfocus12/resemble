import SpeedyTransforms as ST
import RingGrids as RG
import LowerTriangularArrays as LTA
import SpeedyWeather as SW
using Printf: @sprintf
using Random: MersenneTwister

function legpoly(ell, lat)
    ell==0 && return 1
    z = sin(lat)
    ell==1 && return z
    ell==2 && return (3/2)*z^2 - (1/2) 
    ell==3 && return (5/2)*z^3 - (3/2)*z
    error()
end

function legpoly(ell, m, lat)
    m==0 && return legpoly(ell, lat)
    z = sin(lat)
    ell==1 && m==1 && return -sqrt(1-z^2)
    ell==2 && m==2 && return 3*(1-z^2)
    ell==3 && m==2 && return 15*z*(1-z^2)
    error()
end

function test_legpoly()
    seed = 98446
    rng = MersenneTwister(seed)
    ells = [0,1,2,3,1,2,3][:]
    ms =   [0,0,0,0,1,2,2][:]
    n_terms = length(ells) 
    amplitudes = rand(rng, Float32, n_terms)
    phases = 2*pi .* rand(rng, Float32, n_terms)
    
    trunc = 10
    radius = 1.0 
    
    sg = SW.SpectralGrid(trunc=trunc, nlayers=1)
    lons,lats = RG.get_lonlats(sg.grid)
    
    psi_g,zeta_g = [RG.Field(sg.grid) for _=1:2]

    psi_s_predicted,zeta_s_predicted = [zeros(ComplexF32, n_terms) for _=1:2]
    
    for k = 1:n_terms
        ell = ells[k]
        m = ms[k]
        P = legpoly.(ell, m, lats) 
        Z = cos.(m.*(lons .+ phases[k])) # same as (1/2)*(exp(imϕ)exp(imα) + exp(-imϕ)exp(-imα))
        psi_g .+= amplitudes[k] .* Z .* P
        zeta_g .+= amplitudes[k] .* Z .* P .* (-(ell*(ell+1)/radius^2)) 

        normalizer = 1/sqrt((2*ell+1)/(4*pi) * factorial(ell-m)/factorial(ell+m))
        if m > 0; normalizer /= 2; end
        psi_s_predicted[k] = normalizer * amplitudes[k] * exp(1im*m*phases[k])
        zeta_s_predicted[k] = -ell*(ell+1)/radius^2 * psi_s_predicted[k]
    end


    
    # Transform to spectral space
    psi_s = ST.transform(psi_g)
    zeta_s = ST.transform(zeta_g)
    
    psi_s_actual = [psi_s[ell+1,m+1] for (m,ell)=zip(ms,ells)]

    expected_ratios = -ells.*(ells.+1)./radius.^2
    actual_ratios = [zeta_s[ell+1,m+1] ./ psi_s[ell+1,m+1] for (m,ell)=zip(ms,ells)]

    println("psi_s_predicted")
    display(psi_s_predicted)
    println("psi_s_actual")
    display(psi_s_actual)
    println("(expected/actual) coefs:")
    display(psi_s_predicted ./ psi_s_actual)
    
    println("expected_ratios:")
    display(expected_ratios)
    println("actual_ratios:")
    display(actual_ratios)

end

test_legpoly()



