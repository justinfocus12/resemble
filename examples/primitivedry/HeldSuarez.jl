using SpeedyWeather, RingGrids, SpeedyTransforms, UnicodePlots, LowerTriangularArrays
import NCDatasets as NC
using JLD2: jldopen
import Graphs
using Printf: @sprintf
using Statistics: mean, quantile
import Random
using Infiltrator: @infiltrate
using CairoMakie
import Dates

include("../../src/ModAlgEns.jl")

struct HeldSuarezFDIC{NF<:Real} <: AbstractMemberFDIC
    # For files, "<file,dir>path" means with respect to ens.root. "<file,dir>" is just the bare filename 
    init_cond_filepath::Union{Nothing,String} # filename to restart from or 
    output_dirpath::String # also contains other ensemble members
    run_prefix::String
    id::String
    run_number::Int64
    pert::Vector{NF}  # To be interpreted differently depending on the perturbation scheme
    history_filename::String
end
function get_run_filepath(fdic::HeldSuarezFDIC)
    return joinpath(fdic.output_dirpath, @sprintf("%s%s_%d", fdic.run_prefix, fdic.id, fdic.run_number))
end
function netcdf_output_args(fdic::HeldSuarezFDIC)
    return (;
            output = true,
            path = fdic.output_dirpath, 
            run_prefix = fdic.run_prefix,
            id = fdic.id,
            run_number = fdic.run_number,
            run_digits = 1 + floor(Int, log10(fdic.run_number))
           )
end

            


# -------- For the Held-Suarez SpeedyWeather model -----------


Base.@kwdef struct HeldSuarezParams{NF<:Real} <: AbstractPhysicsParams 
    # physical settings for the model. No Speedy types here, but rather keys that specify 
    trunc::Integer = 21 # total wavenumber in spherical harmonics 
    nlayers::Integer = 6
    drag_timescale_days::NF = 1.0  # in the same units as the fun
    diffusion_timescale_days::NF = 1.0/6
    diffusion_timescale_div_days::NF = 1.0/24
    horizontal_diffusion_power::NF = 4.0

    # Time unit that multiplies timestamps in the DS 
    dt_output_seconds::Integer = 6 * 3600
    # Time unit for stepping
    dt_at_T31_seconds::Integer = 2400
    # time origin with respect to which the DSParams init_time is measured 
    origin_year::Integer = 2012
    origin_month::Integer = 12
    origin_day::Integer = 21
end
function NFof(hspar::HeldSuarezParams{NF}) where NF; return NF; end
function time_origin(hspar::HeldSuarezParams)
    return DateTime(hspar.origin_year, hspar.origin_month, hspar.origin_day)
end
function held_suarez_model_setup(hspar::HeldSuarezParams{NF}, start_with_euler::Bool) where NF<:Real
    spectral_grid = SpectralGrid(trunc=hspar.trunc, nlayers=hspar.nlayers, Grid=FullGaussianGrid, dealiasing=3)
    spectrans = SpectralTransform(spectral_grid)
    planet = Earth(NF; daily_cycle=false, axial_tilt=0, seasonal_cycle=false, )
    orography = NoOrography(spectral_grid)
    time_stepping = Leapfrog(spectral_grid; Δt_at_T31=Second(hspar.dt_at_T31_seconds), start_with_euler=start_with_euler) #, robert_filter=NF(0), williams_filter=NF(0))
    model_const_kwargs = (; 
                          forcing=HeldSuarez(spectral_grid), 
                          dynamics_only=true,
                          planet=planet,
                          time_stepping=time_stepping, 
                          orography=orography, 
                          drag=LinearDrag(
                                          spectral_grid;
                                          time_scale=Day(hspar.drag_timescale_days), 
                                         ),
                          horizontal_diffusion=HyperDiffusion(
                                                              spectral_grid;
                                                              time_scale=Day(hspar.diffusion_timescale_days), 
                                                              time_scale_div=Day(hspar.diffusion_timescale_div_days),
                                                              power=hspar.horizontal_diffusion_power,
                                                              power_stratosphere=hspar.horizontal_diffusion_power,
                                                             ),
                         )
    return (; spectral_grid, spectrans, planet, orography, time_stepping, model_const_kwargs)
end

function slice_timeseries(NF::Type{<:Real}, historyfiles::Vector{String}, vblname::String, dimsel::Dict{String,<:Number}; use_vsel::Bool=true)
    (Vsegs,) = ntuple(_->Vector{Vector{NF}}([]), 1)
    tsegs = Vector{Vector{DateTime}}([])
    for (i,dsfile) in enumerate(historyfiles)
        newslice,newtime = NC.NCDataset(dsfile,"r") do ds
            newslice = (use_vsel ? vsel : isel)(ds, vblname, dimsel; dimsout=["time"], dropdims=true)
            newtime = Array(ds["time"])
            return (newslice,newtime)
        end
        if i>1
            @show tsegs[i-1][end], newtime[1]
            @assert (tsegs[i-1][end]==newtime[1])
            if false && !(Vsegs[i-1][end]==newslice[1]) 
                @infiltrate
                error()
            end
        end
        push!(Vsegs, newslice[2:end])
        push!(tsegs, newtime[2:end])
    end
    Vconcat = reduce(vcat, Vsegs)
    tconcat = reduce(vcat, tsegs)
    return Vconcat, tconcat
end

function plot_surftemp_map(historyfile::String, imgfile::String; ax_kwargs::Ornt{NamedTuple}=nothing, hm_kwargs::Ornt{NamedTuple}=nothing)
    if isnothing(ax_kwargs); ax_kwargs = (;); end
    if isnothing(hm_kwargs); hm_kwargs = (;); end
    surftemp,lons,lats = NC.NCDataset(historyfile,"r") do ds
        i_layer = ds.dim["layer"] # very last layer 
        surftemp = isel(ds, "temp", Dict("layer"=>i_layer,"time"=>1); dimsout=["lon","lat"], dropdims=true)
        lons = ds["lon"][:]
        lats = ds["lat"][:]
        return surftemp,lons,lats
    end
    fig = Figure(size=(400,300))
    lout = fig[1,1] = GridLayout()
    ax = Axis(lout[1,1], xlabel="Longitude", ylabel="Latitude", title="Surface temperature"; ax_kwargs...)
    heatmap!(ax, lons, lats, surftemp; colormap=:coolwarm, hm_kwargs...)
    save(imgfile, fig)
end

function plot_surftemp_timeseries(nlayers::Integer, lat::NF, lon::NF, historyfiles::Vector{String}, imgfile::String; ax_kwargs::Ornt{NamedTuple}=nothing, hm_kwargs::Ornt{NamedTuple}=nothing) where NF<:Real
    if isnothing(ax_kwargs); ax_kwargs = (;); end
    if isnothing(hm_kwargs); hm_kwargs = (;); end
    temphist,thist = slice_timeseries(NF, historyfiles, "temp", Dict{String,NF}("layer"=>nlayers, "lon"=>180, "lat"=>45); use_vsel=true)
    plot_timeseries_ccdf(temphist, thist, imgfile; tspan_plot=(thist[end]-Day(30), thist[end]))
end

function vsel(
        ds::NC.NCDataset, 
        vblname::String, 
        dimsel::Dict{String,NF},
        ; 
        dimsout::Union{Nothing,Vector{String}}=nothing,
        dropdims::Bool=false,
    ) where NF<:Real
    dimisel = Dict{String,Integer}()
    for (key,val) in dimsel
        dimisel[key] = argmin(abs.(ds[key] .- dimsel[key]))
    end
    return isel(ds, vblname, dimisel; dimsout=dimsout, dropdims=dropdims)
end


function isel(
        ds::NC.NCDataset, 
        vblname::String, 
        dimisel::Dict{String,<:Integer},
        ; 
        dimsout::Union{Nothing,Vector{String}}=nothing,
        dropdims::Bool=false,
    )
    dimsin = NC.dimnames(ds[vblname])
    @assert isnothing(dimsout) || length(dimsout)==length(dimsin)-length(dimisel)*dropdims
    idx = Vector{Union{Int64,UnitRange{Int64}}}([1:ds.dim[dimname] for dimname=dimsin])
    for (dimname,dimval) in dimisel
        i_dim = findfirst(==(dimname), dimsin)
        idx[i_dim] = dropdims ? dimval : dimval:dimval
    end
    dssliced = ds[vblname][idx...]
    dimssliced = dropdims ? setdiff(dimsin, keys(dimisel)) : dimsin 
    # permute  dimensions if necessary 
    if !isnothing(dimsout)
        perm = collect(1:ndims(dssliced))
        for (i_dim,dimname) in enumerate(dimsout)
            perm[i_dim] = findfirst(==(dimname), dimssliced)
        end
        dssliced = permutedims(dssliced, perm)
    end
    return dssliced
end

function get_L2_norm(F::LowerTriangularArray{NF},layer::Integer) where NF<:Number
    trunc = size(F[:,:,layer], 2, as=Matrix) - 1
    F_L2::NF = 0
    for ell=0:trunc
        for m=0:ell
            F_L2 += (m==0 ? 1 : 2)*abs2(F[ell+1,m+1,layer])
        end
    end
    F_L2 /= (4*pi)
    return F_L2
end
    
function flatten_index_LowerTriangularArrays(trunc, kzon, kmer)
    nrows = trunc + 2 # number of rows of the matrix
    @assert kmer <= kzon <= trunc
    row = kzon + 1
    col = kmer + 1
    iflat = (col-1)*nrows - div(col*(col-1), 2) + row
    return iflat
end



