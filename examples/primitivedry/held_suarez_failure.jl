
# Attempt to reproduce the results of Williams 1978
using CairoMakie
using SpeedyWeather, RingGrids, SpeedyTransforms, UnicodePlots, LowerTriangularArrays
import NCDatasets as NC
using JLD2: jldopen
using Printf: @sprintf
using Statistics: mean
import Random
using Infiltrator: @infiltrate

include("configs_primitivedry.jl")
include("iofuns.jl")

# ------------ Plotting utility functions -------------
function getdim(dim_name, dsvar)
    return findfirst(==(dim_name), NC.dimnames(dsvar))
end
function horizontal_mean(dsvar,latds,lon_dim,lat_dim)
    Nlon,Nlat = size(dsvar)[[lon_dim,lat_dim]] #length.((dsvar["lon"],dsvar["lat"]))
    shape = (d==lat_dim ? 1 : Nlat for d=1:ndims(dsvar))
    shape = ones(Int64, ndims(dsvar))
    shape[lat_dim] = Nlat
    areas = reshape(cosd.(latds), tuple(shape...))
    return sum(dsvar .* areas, dims=(lon_dim,lat_dim)) ./ (Nlon * sum(areas))
end
function ax_style_args()
    return Dict(:titlefont=>:regular, :titlesize=>12, :xlabelsize=>10, :ylabelsize=>10, :xticklabelsize=>8, :yticklabelsize=>8)
end


function select_multiple_dims(arr::AbstractArray, dims::Vector{Int64}, indices::Vector{Int64})
    order = sortperm(dims, rev=true)
    for i = 1:length(indices)
        arr = selectdim(arr, dims[order[i]], indices[order[i]])
    end
    return arr
end



function main()
    #pert_wavenumber_mer, pert_wavenumber_zon = kpert, kpert

    todo = Dict{String,Bool}(
                             "run" =>       1,
                             "plot" =>      1,
                            )

    NF = Float32
    trunc = 31
    nlayers = 20
    diffusion_vor_timescale = 0.1 # days (0.1, 1)
    diffusion_div_timescale = 0.025
    drag_timescale =      1.0 # days (100,1000)
    rngseed = 387
    chunk_duration_dns = 200
    num_chunks_dns = 11
    init_time = (; year=2020, month=1, day=1)
    dir_output_base = joinpath("/net/scratch/jfinkel/resemble/primitivedry","2026-05-07/1/heldsuarez")
    param_string = @sprintf("T%dL%d_diffvor%.0e_diffdiv%.0e_drag%.0e", trunc,nlayers,diffusion_vor_timescale,diffusion_div_timescale,drag_timescale)
    dir_output = joinpath(
                          dir_output_base, 
                          replace(param_string, "."=>"p"),
                         )
    dir_output_data = joinpath(dir_output, "runs")
    dir_output_plots = joinpath(dir_output, "plots")
    mkpath.([dir_output_base,dir_output_data,dir_output_plots])
    
    spectral_grid = SpectralGrid(trunc=trunc, nlayers=nlayers, Grid=FullGaussianGrid, dealiasing=3)
    spectrans = SpectralTransform(spectral_grid)
    model_const_kwargs = (;
                          forcing = HeldSuarez(spectral_grid),
                          drag = LinearDrag(spectral_grid, time_scale=Day(drag_timescale)),
                          dynamics_only = true,
                          planet = Earth(NF; daily_cycle=false, axial_tilt=0, seasonal_cycle=false, ),
                          orography = NoOrography(spectral_grid),
                          horizontal_diffusion = HyperDiffusion(spectral_grid; time_scale=Day(diffusion_vor_timescale), time_scale_div=Day(diffusion_div_timescale), power=4, power_stratosphere=4),
                         )
    sim_kwargs = (; time=DateTime(init_time.year, init_time.month, init_time.day))
    # ------------------------------------------------------
    
    # -------------------- DNS ----------------------------------

    if todo["run"]
        run_another = true
        while run_another
            num_previous_members = length(readdir(dir_output_data))
            icarg = num_previous_members==0 ? (;) : (; initial_conditions=StartFromFile(; run_folder=joinpath(dir_output_data,@sprintf("mem_%04d", num_previous_members)), filename="restart.jld2"))
            model = PrimitiveDryModel(
                                      spectral_grid; 
                                      time_stepping=Leapfrog(spectral_grid; Δt_at_T31=Second(2400)),
                                      model_const_kwargs..., 
                                      icarg...,
                                     )
            
            model.output.output_dt = Second(24 * 3600)
            model.output.overwrite = true
            model.output.path = dir_output_data
            model.output.run_prefix = "mem"
            model.output.run_number = num_previous_members + 1
            #set!(model.time_stepping, Δt=Minute(10))
            sim = initialize!(model; time=DateTime(init_time.year, init_time.month, init_time.day) + Day(num_previous_members*chunk_duration_dns))
            run_another = (model.output.run_number <= num_chunks_dns)
            # ------ run the simulation ----------
            run_another && run!(sim, period=Day(chunk_duration_dns), output=true)
            # TODO wrte out a handy auxiliary metadata file that would allow  
            GC.gc()
        end
    end

    # ------------------- Plot -----------------------
    if todo["plot"]
        output_files = [joinpath(dir_output_data, @sprintf("mem_%04d",i_mem), "output.nc") for i_mem=1:num_chunks_dns]
        function get_zmstats(i_chunk_dns)
            output_file = joinpath(dir_output_data, @sprintf("mem_%04d",i_chunk_dns), "output.nc")
            return NC.NCDataset(output_file, "r") do ds
                londim = getdim("lon",ds["u"])
                latdim = getdim("lat",ds["u"])
                timedim = getdim("time",ds["u"])
                sigmadim = getdim("layer",ds["u"])
                times = ds["time"][:]
                itmin = 1 #searchsortedfirst((times.-times[1])./Dates.Day(1), 200, lt = <=)
                Ntime = length(times) - itmin + 1
                u = selectdim(Array{NF}(ds["u"]), timedim, itmin:length(times))
                T = selectdim(Array{NF}(ds["temp"]), timedim, itmin:length(times))
                sigma = Array{NF}(ds["layer"])
                lat = Array{NF}(ds["lat"])
                ubar = select_multiple_dims(mean(u; dims=[timedim,londim]), [londim, timedim], [1,1])
                u2bar = select_multiple_dims(mean(u.^2; dims=[timedim,londim]), [londim, timedim], [1,1])
                Tbar = select_multiple_dims(mean(T; dims=[timedim,londim]), [londim, timedim], [1,1])
                T2bar = select_multiple_dims(mean(T.^2; dims=[timedim,londim]), [londim, timedim], [1,1])
                (; Ntime, sigma, lat, sigmadim, latdim, ubar, Tbar, u2bar, T2bar)
            end
        end
        zmstats = get_zmstats.(2:num_chunks_dns)
        (; sigma, lat, sigmadim, latdim) = zmstats[1]
        ubars,Tbars,u2bars,T2bars = ((getfield(zmstat,fieldsymb) 
                                      for zmstat=zmstats) 
                                     for fieldsymb=(:ubar,:Tbar,:u2bar,:T2bar))
        Ntimes = (zmstat.Ntime for zmstat=zmstats)
        timefracs = Ntimes ./ sum(Ntimes)
        ubar = sum(ubars .* timefracs)
        Tbar = sum(Tbars .* timefracs)
        u2bar = sum(u2bars .* timefracs)
        T2bar = sum(T2bars .* timefracs)
        uvar = u2bar .- ubar.^2
        Tvar = T2bar .- Tbar.^2

        # To reproduce Figs. 1 and 2 of HS94, need to manually set the limits
        levels_Tbar = collect(range(200, 310; step=20)) .- 273.15
        levels_ubar = collect(range(-16,  24; step=8))
        levels_Tvar = collect(range(5, 40; step=10))
        levels_uvar = collect(range(2, 20; step=4))


        for (fbar, label, abbrv, levels) = (
                                            (ubar, "[𝑢]", "ubar", levels_ubar),
                                            (Tbar, "[𝑇]", "Tbar", levels_Tbar),
                                            (uvar, "[𝑢'²]", "uvar", levels_uvar),
                                            (Tvar, "[𝑇'²]", "Tvar", levels_Tvar),
                                           )
            println("About to plot $(label)")
            fig = Figure(size=(500,300))
            lout = fig[1,1] = GridLayout()
            ax = Axis(lout[1,1], xlabel="lat", ylabel="𝑝/𝑝ₛ", title=label, yreversed=true)
            hm = heatmap!(ax, lat, sigma, fbar; colormap=:coolwarm)
            co = contour!(ax, lat, sigma, fbar; color=:black, levels=levels, labels=true, linestyle=:solid)
            # TODO add contour
            cb = Colorbar(lout[1,2], hm)
            save(joinpath(dir_output_plots, "$(abbrv).png"), fig)
        end
    end
end


main()
