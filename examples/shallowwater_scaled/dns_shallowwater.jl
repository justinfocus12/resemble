using SpeedyWeather, RingGrids, SpeedyTransforms, UnicodePlots, LowerTriangularArrays
import NCDatasets as nc
using CairoMakie
using JLD2: jldopen
using Printf: @sprintf
import Random
using Infiltrator: @infiltrate

function load_ds_variables(var_names::Vector{String}, ds_filename::String)
    var_values = nc.NCDataset(ds_filename, "r") do ds
        vs = Dict{String,Array}()
        for var_name = var_names
            vs[var_name] = Array(ds[var_name])
        end
        vs
    end
    return var_values
end

function getdim(dim_name, dsvar)
    return findfirst(==(dim_name), nc.dimnames(dsvar))
end

function horizontal_mean(dsvar,latds,lon_dim,lat_dim)
    Nlon,Nlat = size(dsvar)[[lon_dim,lat_dim]] #length.((dsvar["lon"],dsvar["lat"]))
    shape = (d==lat_dim ? 1 : Nlat for d=1:ndims(dsvar))
    shape = ones(Int64, ndims(dsvar))
    shape[lat_dim] = Nlat
    areas = reshape(cosd.(latds), tuple(shape...))
    return sum(dsvar .* areas, dims=(lon_dim,lat_dim)) ./ (Nlon * sum(areas))
end

function select_multiple_dims(arr::AbstractArray, dims::Vector{Int64}, indices::Vector{Int64})
    order = sortperm(dims, rev=true)
    for i = 1:length(indices)
        arr = selectdim(arr, dims[order[i]], indices[order[i]])
    end
    return arr
end

function configure_model_output!(output::NetCDFOutput, dir_output_data::String, run_number::Int64)
    output.output_dt = Second(6 * 3600)
    output.overwrite = true
    output.path = dir_output_data
    output.run_prefix = "mem"
    output.run_number = run_number
    return
end

function ax_style_args()
    return Dict(:titlefont=>:regular, :titlesize=>12, :xlabelsize=>10, :ylabelsize=>10, :xticklabelsize=>8, :yticklabelsize=>8)
end

#---------------- Custom forcing ------------------------
struct MyForcing{NF} <: SpeedyWeather.AbstractForcing
    # Linear drag on both vorticity and divergence  (ergo, velocity)
    drag::NF # units of s⁻¹
    rngs::Vector{<:Random.AbstractRNG}

    # Dissipation
    largediss::String
    smalldiss::String

    # Stochastic forcing
    wavenumber::Integer
    wavenumber_halfwidth::Integer
    decor_timescale::NF
    energy_input::NF
    coefs::Vector{NF}
    fnms::Vector{Vector{Complex{NF}}}

    function MyForcing(drag::NF, rngseed::Integer, largediss::String, smalldiss::String, wavenumber::Integer, wavenumber_halfwidth::Integer, decor_timescale::NF, energy_input::NF) where NF
        # here we just allocate arrays of the right size. We initialize them in initialize!
        @assert 1 <= wavenumber-wavenumber_halfwidth-1
        fnms = [zeros(NF, wavenumber+dw+1) for dw=(-wavenumber_halfwidth):wavenumber_halfwidth]
        coefs = zeros(NF, 2*wavenumber+1)
        rngs = [Random.MersenneTwister(rngseed)]
        return new{NF}(drag, rngs, largediss, smalldiss, wavenumber, wavenumber_halfwidth, decor_timescale, energy_input, coefs, fnms)
    end
end

function SpeedyWeather.initialize!(forcing::MyForcing, model::AbstractModel)
    rng = forcing.rngs[1]
    for (i_n,n) in enumerate(forcing.wavenumber .+ (-forcing.wavenumber_halfwidth:forcing.wavenumber_halfwidth))
        forcing.coefs[i_n] = sqrt(
                          2*n*(n+1) * forcing.energy_input / 
                          ((2*n+1) * model.time_stepping.Δt_sec * forcing.wavenumber_halfwidth * 2)
                         )
        for (i_m,m) in enumerate(0:n)
            U = rand(rng, model.spectral_grid.NF)
            forcing.fnms[i_n][i_m] = exp(1im * 2pi * U) #* forcing.coefs[i_n]
        end
    end
    return nothing
end

function get_L2_norm(F::LowerTriangularArray{NF}) where NF<:Number
    N = size(F,2)
    F_L2::NF = 0
    for ell=0:N
        for m=1:ell
            F_L2 += (m==0 ? 1 : 2)*abs2(F[ell+1,m+1])
        end
    end
    F_L2 /= (4*pi)
    return F_L2
end

        

function SpeedyWeather.forcing!(
        diagn::DiagnosticVariables,
        progn::PrognosticVariables,
        forcing::MyForcing,
        lf::Integer,
        model::AbstractModel,
    )
    layer = 1 
    NF = model.spectral_grid.NF
    # Compute and print the energy and enstrophy
    enstrophy_L2 = get_L2_norm(progn.vor[:,:,lf])
    @show enstrophy_L2 
    # Drag
    diagn.tendencies.vor_tend .-= progn.vor[:,:,lf] .* forcing.drag
    diagn.tendencies.div_tend .-= progn.div[:,:,lf] .* forcing.drag
    # Diffusion parameters
    lengthscale = model.planet.radius
    timescale = 24*3600.0
    N = model.spectral_grid.trunc
    if forcing.smalldiss == "off"
        δₕ = 1
        νₕ = 0
    else
        δₕ = 4
        νₕ = 1 / (N*(N+1))^δₕ / 0.1  # the denominator coefficient is the timescale for largest wavenumbers
    end
    if forcing.largediss == "ray"
        νₗ = 0.0001 
        δₗ = 0
        D_ζ = D_δ = D_η = 1.0
    elseif forcing.largediss == "rad"
        νₗ = 1.0
        δₗ = 0
        D_ζ = D_δ = 0.0
        D_η = 1.0 
    elseif forcing.largediss == "hyp"
        νₗ = 0.01
        δₗ = -1
        D_ζ = D_δ = D_η = 1.0 
    elseif forcing.largediss == "off"
        δₗ = 1
        νₗ = 0.0
        D_ζ = D_δ = D_η = 1.0 
    end

    νₕ *= 1/timescale #lengthscale^2/timescale
    νₗ *= 1/timescale #lengthscale^2/timescale
    #@infiltrate
    # For debugging: take ∇² of progn.vor, and compare with -l(l+1) * progn.vor

    for n = 1:N # no diffusion acting at zero wavenumber
        for m = 0:n
            lap_eigval_neg = n*(n+1) * one(NF) #/model.planet.radius^2
            diffusion_operator = -(νₕ*lap_eigval_neg^δₕ + νₗ*lap_eigval_neg^δₗ) 
            if true
                diagn.tendencies.vor_tend[n+1,m+1,layer] += D_ζ * diffusion_operator * progn.vor[n+1,m+1,layer,lf]
                diagn.tendencies.div_tend[n+1,m+1,layer] += D_δ * diffusion_operator * progn.div[n+1,m+1,layer,lf]
                diagn.tendencies.pres_tend[n+1,m+1] +=      D_η * diffusion_operator * progn.pres[n+1,m+1,lf]
            end
            if !all([all(isfinite.(arr)) for arr=(diagn.tendencies.vor_tend,diagn.tendencies.div_tend,diagn.tendencies.pres_tend)])
                error()
            end
        end
    end

    # TODO complete this 
    
    # Forcing parameters 
    rng = forcing.rngs[1]
    memory_coef = exp(-model.time_stepping.Δt_sec / forcing.decor_timescale) # decor small, memory coef ~ exp(-inf) = 0
    normalizer = 0.0
    for (i_n,n) in enumerate(forcing.wavenumber .+ (-forcing.wavenumber_halfwidth:forcing.wavenumber_halfwidth))
        for (i_m,m) in enumerate(0:n)
            U = rand(rng, model.spectral_grid.NF)
            forcing.fnms[i_n][i_m] = memory_coef * forcing.fnms[i_n][i_m] + sqrt(1-memory_coef^2) * exp(1im * 2pi * U) #* forcing.coefs[i_n] 
            znm = progn.vor[n+1,m+1,layer,lf]
            normalizer += conj(znm) * forcing.fnms[i_n][i_m]
            @infiltrate !isfinite(normalizer)
        end
    end
    if normalizer != 0
        for (i_n,n) in enumerate(forcing.wavenumber .+ (-forcing.wavenumber_halfwidth:forcing.wavenumber_halfwidth))
            for (i_m,m) in enumerate(0:n)
                @infiltrate !isfinite(normalizer)
                fnm_scaled = forcing.fnms[i_n][i_m] * forcing.energy_input / normalizer
                diagn.tendencies.vor_tend[n+1,m+1,layer] += fnm_scaled
            end
        end
    end
end
# ----------------------------------------------------


# Plotting functions
#
function animate_field(
        data_filename::String, 
        field_name::String,
        field_label::String, 
        video_filename::String,
        ;
        is_positive::Bool = false,
        const_colorrange::Bool = true, # falsify if decaying
    )
    (time_dim,lat_dim,layer_dim,F_xyzt,lats,lons,times,layers
    ) = (
         nc.NCDataset(data_filename,"r") do ds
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
    Colorbar(lout[1,2], hm)
    colsize!(lout, 1, Relative(0.9))

    framerate = 20
    timestamps = range(1, length(times), step=1)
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
    

    

function main(NF)
    #pert_wavenumber_mer, pert_wavenumber_zon = kpert, kpert
    todo = Dict{String,Bool}(
                             "dns" =>              1,
                             "plot_dns_tser" =>    1,
                             "plot_dns_anim" =>    1,
                            )

    # ------------ Nondimensionalization ----------------
    TIMESCALE::NF = 3600 * 24 # or should I say Day(1) ? 
    LENGTHSCALE::NF = 6371e3
    # ------------ Adjustable parameters ----------------
    # Regarding physics
    trunc = 21
    drag::NF = 0.0
    energy_input::NF = 0.0
    wavenumber = div(trunc,4)
    wavenumber_halfwidth = 2
    decor_timescale::NF = 0.0
    horz_diff_timescale::NF = 0.25 * TIMESCALE  
    rngseed = 387
    largediss = "off"
    smalldiss = "off"
    # Regarding ensemble
    durations_dns = 30 * TIMESCALE 
    init_time = DateTime(2020,1,1)

    # ------------------------------------ end Adjustable parameters ---

    # ----------- Directories -----------
    dir_output_base = joinpath(
                               "/net/scratch/jfinkel/resemble/shallowwater",
                               "2026-04-11/1"
                              )
    param_string = @sprintf("T%d_drag%.1e_hzd%.1e_lgdis%s_smdis%s_eps%.0e_mem%.1e_wave%dpm%d", trunc, drag, horz_diff_timescale, largediss, smalldiss, energy_input, decor_timescale, wavenumber, wavenumber_halfwidth, )
    dir_output = joinpath(dir_output_base, 
                               replace(param_string, "."=>"p"),
                              )
    dir_output_data = joinpath(dir_output_pert, "runs")
    dir_output_plots = joinpath(dir_output_pert, "plots")
    mkpath.([dir_output_base,dir_output_data,dir_output_plots])
    # -------------------------------------- end Directories --------------
    

    # ---------------- Constant shared configurations ------------------------------------
    spectral_grid = SpectralGrid(trunc=trunc, nlayers=1)
    spectrans = SpectralTransform(spectral_grid)
    grid_disp = FullClenshawGrid(48) # for display purposes only 
    londs_disp,latds_disp = get_londlatds(grid_disp)
    orography = NoOrography(spectral_grid) #EarthOrography(spectral_grid)
    forcing = MyForcing(drag, rngseed, largediss, smalldiss, wavenumber, wavenumber_halfwidth, decor_timescale, energy_input)
    # --------------------------------------- end Constant shared configurations ---------

    #
    # ------------------- Baseline model (for postprocessing, too) ---------
    #
    planet = Earth(; radius=1.0, rotation=2pi/TIMESCALE, gravity=9.81/LENGTHSCALE*TIMESCALE^2, length_of_day=1.0)
    model = ShallowWaterModel(
                              spectral_grid; 
                              planet = planet,
                              orography = orography,
                              initial_conditions = 
                              forcing = forcing,
                             )
    model.horizontal_diffusion.time_scale = Second(horz_diff_timescale)
    
    # -------------------- DNS ----------------------------------
    path_prev_chunk = nothing
    current_time = init_time 
    current_conditions = RossbyHaurwitzWave(4, 7.848e-6, 7.848e-6, 1e-10)
    if todo["dns"]
        for i_dns_chunk = 1:num_chunks_dns
            mem = mems_dns[i_dns_chunk]
            model = ShallowWaterModel(spectral_grid; 
                                    initial_conditions = current_conditions,
                                    coriolis = coriolis,
                                    orography = orography,
                                    time_stepping = Leapfrog(spectral_grid, start_with_euler=(i_dns_chunk==1)),
                                    forcing = forcing,
                                   )
            model.horizontal_diffusion.time_scale = Second(0.5*3600)
            configure_model_output!(model.output, dir_output_pert_data, mem)
            sim = initialize!(model; time=current_time)
            sim.prognostic_variables.div[:,:,1] .= 0
            sim.prognostic_variables.pres[:,:,1] .= 0
            n_init,m_init = 10,8
            sim.prognostic_variables.vor[n+1,m+1,1] .= 20.0 * LENGTHSCALE/TIMESCALE
            # ------ Modify the initial conditions -------
            if true #i_dns_chunk == 1
                pres_grid = transform(sim.prognostic_variables.pres[:,1], spectrans)
                pres_scale = maximum(abs.(pres_grid))
                pres_grid .*= (1 .+ pert_grid_unit.*pert_impulsive_mag_rel)
                pres_spec = transform(pres_grid, spectrans)
                sim.prognostic_variables.pres[:,1] .= pres_spec.data
            end
            # ------ run the simulation ----------
            run!(sim, period=Day(durations_dns_chunks[i_dns_chunk]), output=true)
            # -------------------------------------
            path_prev_chunk = joinpath(dir_output_pert_data, @sprintf("mem_%04d",mem)) 
            current_time = sim.prognostic_variables.clock.time
            current_conditions = StartFromFile(; run_folder=path_prev_chunk, filename="restart.jld2")
        end
    end
    # -------------------------------------------------------------
    if todo["plot_dns_tser"]
        times, energies = nc.NCDataset(joinpath(dir_output_data, "output.nc"), "r") do ds
            # TODO make this robust to ordering of dimensions 
            (
             (londim_u,latdim_u),
             (londim_v,latdim_v),
             (londim_h,latdim_h),
            ) = (
                 (
                  getdim(cname, ds[fname])
                  for cname=["lon","lat"]
                 )
                 for fname=["u","v","eta"]
                )
            latds = Array(ds["lat"])
            u,v,h = (Array(ds[fname]) for fname=("u","v","eta"))
            kinetic_energy_mean = (
                                   horizontal_mean(u.^2, latds, londim_u, latdim_u) .+ 
                                   horizontal_mean(v.^2, latds, londim_v, latdim_v)
                                  ) ./ 2
            potential_energy_mean = horizontal_mean(h.^2, latds, londim_h, latdim_h) .* (model.planet.gravity/2)
            energies = kinetic_energy_mean[:] .+ potential_energy_mean[:]
            times = Array(ds["time"])
            times,energies
        end

        fig = Figure()
        lout = fig[1,1] = GridLayout()
        ax = Axis(lout[1,1], xlabel="Time", ylabel="Mean energy", yscale=log10)
        lines!(ax, 1:length(times), energies; color=:black)
        save(joinpath(dir_output_pert_plots,"dns_tser_energy.png"), fig)
    end

    if todo["plot_dns_anim"]
        # Animate vorticity 
        field_name = "vor"
        field_label = "ζ [𝑠⁻¹]"
        animate_field(
                      joinpath(dir_output_data, "output.nc"),
                      field_name, 
                      field_label,
                      joinpath(dir_output_plots, @sprintf("dns_anim_%s.mp4", field_name)),
                      ;
                      is_positive=false,
                      const_colorrange=false,
                     )
    end
end


NFSpeedy = Float32
main(NFSpeedy)
