# -------- Clock logic ----------
struct Clock{Ngears}
    bases::NTuple{Ngears,Int64} 
    positions::MVector{Ngears,Int64}
end
function Clock(bases::NTuple{Ngears,Int64}) where Ngears 
    positions = MVector{Ngears,Int64}([0 for _=1:Ngears])
    return Clock{Ngears}(bases, positions)
end
function Clock(bases::NTuple{Ngears,Int64}, positions::NTuple{Ngears,Int64}) where Ngears
    return Clock{Ngears}(bases, MVector{Ngears,Int64}([positions...]))
end
function Clock(par::TBHParams)
    return Clock((typemax(Int64), par.dtstep_inv))
end
function addclocks!(A::Clock{Ngears}, B::Clock{Ngears}) where Ngears
    @assert all(A.bases .== B.bases)
    A.positions .+= B.positions
    carryoverflow!(A)
end
function incrementclock!(A::Clock{Ngears}) where Ngears
    A.positions[Ngears] += 1
    carryoverflow!(A)
end
function carryoverflow!(A::Clock{Ngears}) where Ngears
    for n = Ngears:-1:1
        overflow = A.positions[n] - (A.bases[n] - 1)
        if overflow >= 1
            if n == 1; error("Overflow!"); end
            A.positions[n-1] += div(overflow-1, A.bases[n]) + 1
            A.positions[n] = mod(overflow-1, A.bases[n]) 
        end
    end
end
function addclocks(A::Clock{Ngears}, B::Clock{Ngears}) where Ngears
    C = Clock(A.bases, A.positions)
    addclocks!(C, B)
    return C
end
function subtractclocks!(A::Clock{Ngears}, B::Clock{Ngears}) where Ngears
    @assert all(A.bases .== B.bases)
    A.positions .-= B.positions
    carryunderflow!(A)
end
function carryunderflow!(A::Clock{Ngears}) where Ngears
    for n = Ngears:-1:1
        if A.positions[n] < 0
            if n == 1; error("Underflow!"); end
            A.positions[n-1] -= div(-(A.positions[n]-1), A.bases[n]) + 1
            A.positions[n] = A.bases[n] - mod(-A.positions[n], A.bases[n])
        end
    end
end
function subtractclocks(A::Clock{Ngears}, B::Clock{Ngears}) where Ngears
    C = Clock(A.bases, A.positions)
    subtractclocks!(C, B)
    return C
end
function currenttime(clock::Clock{Ngears}, NFr::Type{<:Real}) where NGears #::TBHSim,par::TBHParams{NFr}) where NFr<:Real
    t = Rational{Int64}(clock.positions[1])  #NFr(clock.positions[1])
    b = 1
    for i = 2:Ngears
        b *= clock.bases[i]
        t += clock.positions[i] // b
    end
    return t
end


function clockfloor(t::NFr, bases::NTuple{Ngears,Int64}, dt::NFr) where {NFr<:Real,Ngears<:Integer}
    C = Clock(bases) 
    tremain = t
    for n = 1:Ngears
        C.positions[n] = div(tremain, dts[n])
        tremain -= mod(tremain, dts[n])
    end
    return C
end
function clockfloor(t::NFr, par::TBHParams{NFr}) where NFr<:Real
    C = Clock(par)
    bases = (NFr(1.0), NFr(1/par.dtstep_inv))
    return clockfloor(t, bases)
end

function totaltimesteps(dclock::Clock{2})
    return dclock.bases[2]*dclock.positions[1] + dclock.positions[2]
end
