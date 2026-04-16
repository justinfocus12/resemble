using CairoMakie
import NCDatasets as NC
using Printf: @sprintf

function animate_field(
        data_filename::String, 
        field_name::String,
        field_label::String, 
        video_filename::String,
        ;
        is_positive::Bool = false,
        const_colorrange::Bool = true, # falsify if decaying
        add_colorbar::Bool = true,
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


    lats = reverse(lats)
    F_xyzt = reverse(F_xyzt; dims=lat_dim)

    axargs = ax_style_args()
    cmap_args = begin
        F_layer1 = selectdim(F_xyzt, layer_dim, 1)
        if is_positive
            Dict(:colormap=>:amp, :colorrange=>(0, maximum(F_layer1)))
        else
            Dict(:colormap=>:coolwarm, :colorrange=>[-1,1].*maximum(abs.(F_layer1)))
        end
    end
    if !const_colorrange
        delete!(cmap_args, :colorrange)
    end

    function F_xy_snapshot(it::Int64)
        F_xyz = select_multiple_dims(F_xyzt, [time_dim,layer_dim], [it, 1])
    end


    it = Observable(1)
    F_xy = @lift(F_xy_snapshot($it))
    title = @lift(@sprintf("%s at 𝑡=%d", field_label, $it))

    fig = Figure(size=(400,300))
    lout = fig[1,1] = GridLayout()
    ax = Axis(lout[1,1]; xlabel="lon", ylabel="lat", title=title, axargs...)
    hm = heatmap!(ax, lons, lats, F_xy; cmap_args...)
    if add_colorbar
        Colorbar(lout[1,2], hm, ticklabelsvisible=false)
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
                             "plot_dns_tser" =>    1,
                             "plot_dns_anim" =>    1,
                            )

    (;
     TIMESCALE, LENGTHSCALE, 
     trunc, 
     drag, 
     forcing_wavenumber, 
     forcing_wavenumber_halfwidth, 
     forcing_strength, 
     forcing_decor_timescale, 
     horz_diff_timescale, 
     horz_diff_power,
     rngseed, 
     duration_dns,
     init_time,
     dir_output_base,
     param_string, 
     dir_output,
     dir_output_data,
     dir_output_plots
    ) = get_dns_params()

    if todo["plot_dns_tser"]
        times, energies = NC.NCDataset(joinpath(dir_output_data, "mem_0001", "output.nc"), "r") do ds
            # TODO make this robust to ordering of dimensions 
            (
             (londim_u,latdim_u),
             (londim_v,latdim_v),
             (londim_vor,latdim_vor),
            ) = (
                 (
                  getdim(cname, ds[fname])
                  for cname=["lon","lat"]
                 )
                 for fname=["u","v","vor"]
                )
            latds = Array(ds["lat"])
            u,v,vor = (Array(ds[fname]) for fname=("u","v","vor"))
            kinetic_energy_mean = (
                                   horizontal_mean(u.^2, latds, londim_u, latdim_u) .+ 
                                   horizontal_mean(v.^2, latds, londim_v, latdim_v)
                                  ) ./ 2
            energies = kinetic_energy_mean[:] 
            times = Array(ds["time"])
            times,energies
        end

        fig = Figure()
        lout = fig[1,1] = GridLayout()
        ax = Axis(lout[1,1], xlabel=@sprintf("Time [days since %s]", DateTime(times[1])), ylabel="Mean energy", yscale=log10)
        lines!(ax, (times.-times[1])./Day(1), energies; color=:black)
        save(joinpath(dir_output_plots,"dns_tser_energy.png"), fig)
    end

    # TODO plot spectrum 

    if todo["plot_dns_anim"]
        # Animate vorticity 
        for (field_name,field_label) in (
                                         ("vor","ζ [𝑠⁻¹]"),
                                        )
            animate_field(
                          joinpath(dir_output_data, "mem_0001", "output.nc"),
                          field_name, 
                          field_label,
                          joinpath(dir_output_plots, @sprintf("dns_anim_%s.mp4", field_name)),
                          ;
                          is_positive=false,
                          const_colorrange=false,
                          add_colorbar=true,
                         )
        end
    end
    
end

plot_dns()
