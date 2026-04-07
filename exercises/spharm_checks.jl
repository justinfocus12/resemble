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

function get_normalizer(ell, m)
    # N[ℓ,m]² = 4π/(2ℓ+1) * (ℓ+m)!/(ℓ-m)!
    normalizer = sqrt((4*pi)/(2*ell+1) * factorial(ell+m)/factorial(ell-m))
    if m > 0
        normalizer /= 2
    end
    return normalizer
end

function test_legpoly()
    seed = 98446
    rng = MersenneTwister(seed)
    ells = [0,1,2,3,1,2,3][:]
    ms =   [0,0,0,0,1,2,2][:]
    n_terms = length(ells) 
    amplitudes = rand(rng, Float32, n_terms)
    phases = 2*pi .* rand(rng, Float32, n_terms)
    
    trunc = 42
    radius = 1.0 
    
    sg = SW.SpectralGrid(trunc=trunc, nlayers=1)
    lons,lats = RG.get_lonlats(sg.grid)
    
    psi_g,psi_lap_g,zeta_g = [RG.Field(sg.grid) for _=1:3]

    (
     psi_s_pred,psi_lap_s_pred,zeta_s_pred,
     psi_s_actual,psi_lap_s_actual,zeta_s_actual,
    ) = [zeros(ComplexF32, n_terms) for _=1:6]

    (enstrophy_pred,psil2_pred) = [zero(ComplexF32) for _=1:2] # In both cases, normalize by area

    
    for k = 1:n_terms
        ell = ells[k]
        m = ms[k]
        P = legpoly.(ell, m, lats)  # unnormalized Legendre Polynomials
        Z = cos.(m.*(lons .+ phases[k])) # same as (1/2)*(exp(imϕ)exp(imα) + exp(-imϕ)exp(-imα))
        psi_g .+=     amplitudes[k] .* Z .* P
        zeta_g .+=    amplitudes[k] .* Z .* P .* (-(ell*(ell+1)/radius^2)) 

        # predict what the coefficients will be in spectral space
        eigval = -ell*(ell+1)/radius^2
        normalizer = get_normalizer(ell,m)
        psi_s_pred[k]  = normalizer * amplitudes[k] * exp(1im*m*phases[k])
        zeta_s_pred[k]    = eigval * psi_s_pred[k]
        psi_lap_s_pred[k] = eigval * psi_s_pred[k]

        symmetry_factor = m==0 ? 1 : 2
        enstrophy_pred += symmetry_factor * abs2(zeta_s_pred[k]) / (4*pi*radius^2)
        psil2_pred += symmetry_factor * abs2(psi_s_pred[k]) / (4*pi*radius^2)
    end

    # To compute enstrophy ham-fistedly, convert to a non-reduced grid
    g_clenshaw = RG.FullClenshawGrid(400)
    londs_clenshaw,latds_clenshaw = RG.get_londlatds(g_clenshaw)
    zeta_g_clenshaw = RG.interpolate(londs_clenshaw, latds_clenshaw, zeta_g)
    psi_g_clenshaw = RG.interpolate(londs_clenshaw, latds_clenshaw, psi_g)
    enstrophy_actual = sum(zeta_g_clenshaw.^2 .* cosd.(latds_clenshaw)) / sum(cosd.(latds_clenshaw))
    psil2_actual = sum(psi_g_clenshaw.^2 .* cosd.(latds_clenshaw)) / sum(cosd.(latds_clenshaw))
    
    # Transform to spectral space
    psi_s = ST.transform(psi_g)
    zeta_s = ST.transform(zeta_g)
    psi_lap_s = ST.∇²(psi_s) 
    psi_lap_g = ST.transform(psi_lap_s)
    
    for k = 1:n_terms
        ell = ells[k]
        m = ms[k]
        psi_s_actual[k] = psi_s[ell+1,m+1]
        zeta_s_actual[k] = zeta_s[ell+1,m+1]
        psi_lap_s_actual[k] = psi_lap_s[ell+1,m+1]
    end

    println("psi_s_<pred,actual>")
    display(hcat(psi_s_pred, psi_s_actual))
    println("zeta_s_<pred,actual>")
    display(hcat(zeta_s_pred, zeta_s_actual))
    println("psi_lap_s_<pred,actual>")
    display(hcat(psi_lap_s_pred, psi_lap_s_actual))
    println("enstrophy_<pred,actual>")
    display([enstrophy_pred, enstrophy_actual]')
    println("psil2_<pred,actual>")
    display([psil2_pred, psil2_actual]')
    

end

test_legpoly()
