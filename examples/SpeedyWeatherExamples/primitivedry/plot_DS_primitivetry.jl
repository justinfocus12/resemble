using CairoMakie
import NCDatasets as NC
import SpeedyTransforms as ST
import RingGrids as RG
import LowerTriangularArrays as LTA
import UnicodePlots as UP
import Dates
using Statistics: mean
using Printf: @sprintf
using Infiltrator: @infiltrate

include("configs_primitivedry.jl")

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


function read_transform_gridded_field(NF, data_filename::String, field_name::String; layer=nothing)
    (; f, times, lons, lats) = NC.NCDataset(data_filename, "r") do ds
        times = Array(ds["time"])
        lons = Array{NF}(ds["lon"])
        lats = Array{NF}(ds["lat"])
        if isnothing(layer)
            f = Array{NF}(ds[field_name])
        else
            f = Array{NF}(ds[field_name][:,:,layer,:])
        end
        return (; times, lats, lons, f)
    end
    f_g = RG.FullGaussianField(reshape(f, (length(lons)*length(lats), length(times))))
    f_s = ST.transform(f_g)
    spectrans = ST.SpectralTransform(f_g.grid)
    return (; f_g, f_s, times, lons, lats, spectrans)
end

function writing_reading_rithmetic_test()
    NF = Float32
    trunc = 5
    tmax = 10
    times = collect(range(0,tmax,step=0.25))
    Ntime = length(times)

    # Construct a field from known spherical harmonics
    ells = [3,5]
    ms = [2,3]
    omegas = Vector{NF}(2*pi ./ [tmax/2, tmax/3])
    init_phases = Vector{NF}(2*pi .* [0.1,0.3])
    Fellms_abs = Vector{NF}([3.0,5.0])
    F_s = LTA.LowerTriangularArray(zeros(Complex{NF}, (trunc+1, trunc+1, Ntime)))
    for i = 1:length(ells)
        for i_t=1:Ntime
            F_s[ells[i]+1,ms[i]+1,i_t] = Fellms_abs[i]*exp(1im*(omegas[i].*times[i_t] - init_phases[i]))
        end
    end

    F_g1 = ST.transform(F_s)
    g1 = F_g1.grid # can't figure out how to determine nlat_half manually 
    spectrans_g1 = ST.SpectralTransform(g1)

    # Put onto a different-resolution grid
    g2 = RG.FullGaussianGrid(48)
    lons_g2 = RG.get_lon(g2)
    lats_g2 = RG.get_lat(g2)
    londs_g2_vec,latds_g2_vec = RG.get_londlatds(g2)
    Nlon_g2 = length(lons_g2)
    Nlat_g2 = length(lats_g2)
    F_g2 = zeros(NF, (Nlon_g2,Nlat_g2,Ntime))
    for (i_t,t) in enumerate(times)
        F_g2[:,:,i_t] .= reshape(RG.interpolate.(londs_g2_vec, latds_g2_vec, Ref(F_g1[:,i_t])), (Nlon_g2,Nlat_g2))
    end

    # Write to NetCDF
    NC.NCDataset("nctranstest.nc","c") do ds
        NC.defDim(ds,"lon",Nlon_g2)
        NC.defDim(ds,"lat",Nlat_g2)
        NC.defDim(ds,"time",Ntime)

        NC.defVar(ds,"lon",NF,("lon",))
        NC.defVar(ds,"lat",NF,("lat",))
        NC.defVar(ds,"time",NF,("time",))

        ds["lon"] .= lons_g2
        ds["lat"] .= lats_g2
        ds["time"] .= times

        fire = NC.defVar(ds,"fire",NF,("lon","lat","time"))
        fire .= F_g2
    end


    # read back to NetCDF
    (; lons, lats, times, fire) = NC.NCDataset("nctranstest.nc","r") do ds
        lons = Array(ds["lon"])
        lats = Array(ds["lat"])
        times = Array(ds["time"])
        fire = Array(ds["fire"])
        (; lons, lats, times, fire)
    end

    F_g3 = RG.FullGaussianField(reshape(fire, (length(lons)*length(lats), length(times))))
    F_s3 = ST.transform(F_g3) 

    #g3 = RG.FullGaussianGrid(div(length(lats)+1, 2))
    #spectrans_g3 = ST.SpectralTransform(g3)
    #trunc_g3 = spectrans_g3.spectrum.lmax - 1

    #F_s3 = LTA.LowerTriangularArray(zeros(Complex{NF},trunc_g3+1,trunc_g3+1,length(times)))
    #for i_t = 1:length(times)
    #    F_s3_t = ST.transform(RG.Field(vec(fire[:,:,i_t]), g3))
    #    for ell = 0:trunc_g3
    #        for m = 0:ell
    #            F_s3[ell+1,m+1,i_t] = F_s3_t[ell+1,m+1]
    #        end
    #    end
    #end
    #F_g3 = ST.transform(F_s3)
    return (; lons, lats, fire, F_s3, F_g3)
end


function animate_field(
        data_filename::String, 
        field_name::String,
        field_label::String, 
        video_filename::String,
        init_time::Dates.DateTime,
        ;
        is_positive::Bool = false,
        const_colorrange::Bool = true, # falsify if decaying
        add_colorbar::Bool = true,
        layer::Integer = 1,
    )
    (time_dim,lat_dim,layer_dim,F_xyzt,lats,lons,times,layers
    ) = (
         NC.NCDataset(data_filename,"r") do ds
             time_dim,lat_dim,layer_dim = map(dim_name->getdim(dim_name,ds[field_name]), ("time","lat","layer"))
             F_xyzt, lats, lons, times, layers = map(dim_name->Array(ds[dim_name]), (field_name, "lat","lon","time","layer"))
             F_xyzt = reverse(F_xyzt; dims=lat_dim)
             time_dim,lat_dim,layer_dim,F_xyzt,lats,lons,times,layers 
         end
        )
    @show layer_dim

    F_xyt = (isnothing(layer_dim) ? F_xyzt : selectdim(F_xyzt, layer_dim, layer:layer))


    lats = reverse(lats)
    F_xyt = reverse(F_xyt; dims=lat_dim)

    axargs = ax_style_args()
    cmap_args = begin
        if is_positive
            Dict(:colormap=>:amp, :colorrange=>(minimum(F_xyt), maximum(F_xyt)))
        else
            Dict(:colormap=>:coolwarm, :colorrange=>[-1,1].*maximum(abs.(F_xyt)))
        end
    end
    if !const_colorrange
        delete!(cmap_args, :colorrange)
    end


    function F_xy_snapshot(it::Int64)
        if isnothing(layer_dim) 
            return selectdim(F_xyt, time_dim, it) 
        else
            return select_multiple_dims(F_xyt, [time_dim,layer_dim], [it, 1])
        end
    end

    sigma_label_suffix = isnothing(layer_dim) ? "" : @sprintf("(σ = %.2f)", layer/length(layers))

    it = Observable(1)
    F_xy = @lift(F_xy_snapshot($it))
    title = @lift(@sprintf("%s at 𝑡=%.2f %s", field_label, (times[$it]-init_time)/Dates.Day(1), sigma_label_suffix, ))

    fig = Figure(size=(500,350))
    lout = fig[1,1] = GridLayout()
    ax = Axis(lout[1,1]; xlabel="lon", ylabel="lat", title=title, axargs...)
    hm = heatmap!(ax, lons, lats, F_xy; cmap_args...)
    if add_colorbar
        Colorbar(lout[1,2], hm, ticklabelsvisible=true)
        colsize!(lout, 1, Relative(0.9))
    end

    framerate = 20
    timestamps = range(1, min(1000,length(times)), step=1)
    record(fig, video_filename, timestamps; framerate=framerate) do iit
        it[] = iit
    end

end

function plot_snapshot(
        data_filename::String, 
        field_name::String, 
        field_label::String, 
        i_t::Int64,  # the time index to plot 
        figure_filename::String,
        ;
        is_positive::Bool = false, 
        const_colorrange::Bool = true,
    )
    ds = load_ds_variables([field_name,"lon","lat","time"], data_filename)
    fig = Figure(size=(450,225))
    lout = fig[1,1] = GridLayout()
    axargs = ax_style_args()
    ax = Axis(lout[1,1]; xlabel="Lon", ylabel="Lat", title=@sprintf("%s, 𝑡=%s", field_label, ds["time"][i_t]), axargs...)
    cmap_args = begin
        if is_positive
            Dict(:colormap=>:amp, :colorrange=>(0, maximum(ds[field_name])))
        else
            Dict(:colormap=>:coolwarm, :colorrange=>[-1,1].*maximum(abs.(ds[field_name])))
        end
    end
    if !const_colorrange
        delete!(cmap_args, :colorrange)
    end
    hm = heatmap!(ax, ds["lon"], reverse(ds["lat"]), reverse(ds[field_name][:,:,1,i_t]; dims=2); cmap_args...)
    cbar = Colorbar(lout[1,2], hm; ticklabelsize=axargs[:xticklabelsize])
    @show figure_filename
    save(figure_filename, fig)

end
    

    

function plot_dns()

    todo = Dict{String,Bool}(
                             "plot_dns_spec" =>    1,
                             "plot_dns_tser" =>    1,
                             "plot_dns_anim" =>    1,
                             "plot_dns_zmstats" => 1, # zonal-mean zonal wind 
                            )

    (;
     NF,
     trunc, 
     nlayers,
    ) = get_sim_params()
    (;
     rngseed, 
     chunk_duration_dns,
     num_chunks_dns,
     init_time,
     param_string, 
     dir_output_base,
     dir_output,
     dir_output_data,
     dir_output_plots
    ) = get_dns_params()

    output_files = [joinpath(dir_output_data, @sprintf("mem_%04d",i_mem), "output.nc") for i_mem=1:num_chunks_dns]
    if todo["plot_dns_tser"]

        times,energy_horzmean,energy_midlat_midlev = [zeros(NF,0) for _=1:3]
        sigma_midlev = zero(NF)
        for i_mem = 1:num_chunks_dns
            times_mem, energy_horzmean_mem, energy_midlat_midlev_mem, sigma_midlev = NC.NCDataset(output_files[i_mem], "r") do ds
                # TODO make this robust to ordering of dimensions 
                (
                 (londim_u,latdim_u,layerdim_u),
                 (londim_v,latdim_v,layerdim_v),
                 (londim_vor,latdim_vor,layerdim_vor),
                ) = (
                     (
                      getdim(cname, ds[fname])
                      for cname=["lon","lat","layer"]
                     )
                     for fname=["u","v","vor"]
                    )
                latds = Array(ds["lat"])
                layer = 1 #div(nlayers,2)
                u = Array(selectdim(ds["u"], layerdim_u, layer))
                v = Array(selectdim(ds["v"], layerdim_v, layer))
                kinetic_energy_mean = (
                                       horizontal_mean(u.^2, latds, londim_u, latdim_u) .+ 
                                       horizontal_mean(v.^2, latds, londim_v, latdim_v)
                                      ) ./ 2
                energy_horzmean_mem = kinetic_energy_mean[:] 
                # Select a point at which to measure 
                sigma_midlev = ds["layer"][layer]
                i_lon_mid = argmin(abs.(ds["lon"] .- 180))
                i_lat_mid = argmin(abs.(ds["lat"] .- 45))
                u_mid = select_multiple_dims(ds["u"], [londim_u,latdim_u,layerdim_u], [i_lon_mid,i_lat_mid,layer])[:]
                v_mid = select_multiple_dims(ds["v"], [londim_v,latdim_v,layerdim_v], [i_lon_mid,i_lat_mid,layer])[:]

                energy_midlat_midlev_mem = (u_mid.^2 .+ v_mid.^2)./2
                times_mem = Array(ds["time"])
                times_mem,energy_horzmean_mem,energy_midlat_midlev_mem,sigma_midlev
            end
            times = vcat(times, times_mem)
            energy_horzmean = vcat(energy_horzmean, energy_horzmean_mem)
            energy_midlat_midlev = vcat(energy_midlat_midlev, energy_midlat_midlev_mem)
        end

        fig = Figure(size=(600,300))
        lout = fig[1,1] = GridLayout()
        ax = Axis(lout[1,1], xlabel=@sprintf("Time [days since %s]", Dates.DateTime(times[1])), ylabel="Mean energy", yscale=log10, xgridvisible=false, ygridvisible=false)
        lines!(ax, (times.-times[1])./Dates.Day(1), energy_horzmean; color=:black, label="Horizontal mean")
        lines!(ax, (times.-times[1])./Dates.Day(1), energy_midlat_midlev; color=:dodgerblue, label=@sprintf("45ᵒN, 180ᵒE"))
        Legend(lout[1,2], ax, @sprintf("σ = %.2f", sigma_midlev); framevisible=false)
        colsize!(lout, 1, Relative(4/5))
        save(joinpath(dir_output_plots,"dns_tser_energy.png"), fig)
        println("\nplotted dns energy timeseries\n")
    end
    if todo["plot_dns_zmstats"]
        function get_zmstats(i_chunk_dns)
            return NC.NCDataset(output_files[i_chunk_dns], "r") do ds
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

    if todo["plot_dns_spec"]
        for (field_name,field_label,layer) = (("vor","ζ",1),("mslp","𝑝ₛ",nothing))
            (; lons,lats,times,f_g,f_s,spectrans) = read_transform_gridded_field(NF, output_files[end], field_name; layer=layer)
            trunc = spectrans.spectrum.lmax-1
            fig = Figure(size=(400,400))
            lout = fig[1,1] = GridLayout()
            itlims = [length(times)-10, length(times)]
            ax = Axis(lout[1,1], xlabel="ℓ", ylabel="𝑚", title=@sprintf("Mean %s spectrum from %s to %s", field_label, Dates.format(times[itlims[1]], "yyyy-mm-dd"), Dates.format(times[itlims[2]], "yyyy-mm-dd")))
            itlims = [length(times)-10, length(times)]
            f_s_abs2_mean = (FF->(FF==0 ? NaN : FF)).(Matrix(LTA.LowerTriangularMatrix(vec(mean(abs2.(f_s[:,itlims[1]:itlims[2]].data); dims=2)), trunc+1, trunc+1)))
            hm = heatmap!(ax, 0:trunc, 0:trunc, f_s_abs2_mean; colormap=:amp, colorscale=log10)
            cbar = Colorbar(lout[1,2], hm)
            save(joinpath(dir_output_plots, "dns_spectrum_$(field_name)_$(layer).png"), fig,)
        end
        println("\nplotted dns energy spectrum\n")
    end



    # TODO plot spectrum 

    if todo["plot_dns_anim"]
        # Animate vorticity 
        for (field_name,field_label,layer,is_positive) in (
                                               ("temp","𝑇ₛ [ᵒC]",nlayers,true),
                                               ("mslp","𝑝ₛ [hPa]",1,true),
                                               ("u","𝑢 [𝑚/𝑠]",div(nlayers,2),false),
                                               ("vor","ζ [𝑠⁻¹]",div(nlayers,2),false),
                                              )
            animate_field(
                          output_files[end],
                          field_name, 
                          field_label,
                          joinpath(dir_output_plots, @sprintf("dns_anim_%s_layer%d.mp4", field_name,layer)),
                          Dates.DateTime(init_time.year, init_time.month, init_time.day),
                          ;
                          is_positive=is_positive,
                          const_colorrange=true,
                          add_colorbar=true,
                          layer=layer,
                         )
            println("animated $(field_label)")
        end
    end
    
end

plot_dns()
#(; lons, lats, fire, F_s3, F_g3) = reading_writing_rithmetic_test()
