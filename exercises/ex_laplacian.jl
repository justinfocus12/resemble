import SpeedyTransforms as ST
import RingGrids as RG
import LowerTriangularArrays as LTA
import SpeedyWeather as SW
using Printf: @sprintf

function legpoly_m0(ell, lat)
    z = sin(lat)
    if ell == 0
        return 1
    elseif ell == 1
        return z
    elseif ell == 2
        return (3/2)*z^2 - (1/2)
    elseif ell == 3
        return (5/2)*z^3 - (3/2)*z
    else
        error()
    end
end

function test_legpoly()

    ells = [0,1,2,3]
    ms = [0,0,0,0]
    As = [78,903,42,17]
    
    trunc = 10
    radius = 1.0 
    
    sg = SW.SpectralGrid(trunc=trunc, nlayers=1)
    lons,lats = RG.get_lonlats(sg.grid)
    
    psi_g,zeta_g = [RG.Field(sg.grid) for _=1:2]
    
    for (i_ell,ell) in enumerate(ells)
        P = legpoly_m0.(ell, lats)
        psi_g .+= As[i_ell] .* P
        zeta_g .+= As[i_ell] .* (-(ell*(ell+1)/radius^2)) .* P
    end
    
    # Transform to spectral space
    psi_s = ST.transform(psi_g)
    zeta_s = ST.transform(zeta_g)
    
    expected_amplitudes = As .* sqrt.((2 .* ells .+ 1) ./ (4*pi) .* factorial.(ells.-ms)./factorial.(ells.+ms)) # missing something about the conugate 
    actual_amplitudes = [psi_s[ell+1,m+1] for (m,ell)=zip(ms,ells)]

    expected_ratios = -ells.*(ells.+1)./radius.^2
    actual_ratios = [zeta_s[ell+1,m+1] ./ psi_s[ell+1,m+1] for (m,ell)=zip(ms,ells)]

    println("expected_amplitudes")
    display(expected_amplitudes)
    println("actual_amplitudes")
    display(actual_amplitudes)
    println("(actual/expected) amplitudes:")
    display(actual_amplitudes ./ expected_amplitudes)
    
    println("expected_ratios:")
    display(expected_ratios)
    println("actual_ratios:")
    display(actual_ratios)

end

test_legpoly()



