
# Attempt to reproduce the results of Williams 1978
using SpeedyWeather, RingGrids, SpeedyTransforms, UnicodePlots, LowerTriangularArrays
import NCDatasets as NC
using JLD2: jldopen
using Printf: @sprintf
import Random
using Infiltrator: @infiltrate

include("config_dns_primitivedry.jl")

function load_ds_variables(var_names::Vector{String}, ds_filename::String)
    var_values = NC.NCDataset(ds_filename, "r") do ds
        vs = Dict{String,Array}()
        for var_name = var_names
            vs[var_name] = Array(ds[var_name])
        end
        vs
    end
    return var_values
end


function configure_model(spectral_grid, model_const_kwargs::NamedTuple, init_time::NamedTuple, dir_output_data::String, chunk_duration_dns::Integer)
    num_previous_members = length(readdir(dir_output_data))
    time_stepping = Leapfrog(spectral_grid; Δt_at_T31=Second(1200))
    if num_previous_members == 0
        model = PrimitiveDryModel(
                                  spectral_grid; 
                                  time_stepping=time_stepping,
                                  model_const_kwargs...
                                 )
    else
        model = PrimitiveDryModel(
                                  spectral_grid; 
                                  time_stepping=time_stepping,
                                  model_const_kwargs..., 
                                  initial_conditions=StartFromFile(; run_folder=joinpath(dir_output_data,@sprintf("mem_%04d", num_previous_members)), filename="restart.jld2")
                                 )
    end
    model.output.output_dt = Day(1) #Second(6 * 3600)
    model.output.overwrite = true
    model.output.path = dir_output_data
    model.output.run_prefix = "mem"
    model.output.run_number = num_previous_members + 1
    set!(model.time_stepping, Δt=Minute(10))
    sim = initialize!(model; time=DateTime(init_time.year, init_time.month, init_time.day) + Day(num_previous_members*chunk_duration_dns))
    # set initial conditions if they exist
    return model,sim
end

#---------------- Custom forcing ------------------------
struct MyForcing{NF} <: SpeedyWeather.AbstractForcing
    # Linear drag on both vorticity and divergence  (ergo, velocity)
    drag::NF # units of s⁻¹
    rngs::Vector{<:Random.AbstractRNG}

    # Stochastic forcing
    wavenumber::Integer
    wavenumber_halfwidth::Integer
    decor_timescale::NF
    strength::NF
    coefs::Vector{NF}
    fnms::Vector{Vector{Complex{NF}}}

    function MyForcing(drag::NF, rngseed::Integer, wavenumber::Integer, wavenumber_halfwidth::Integer, decor_timescale::NF, strength::NF) where NF
        # here we just allocate arrays of the right size. We initialize them in initialize!
        @assert 1 <= wavenumber-wavenumber_halfwidth-1
        fnms = [zeros(NF, wavenumber+dw+1) for dw=(-wavenumber_halfwidth):wavenumber_halfwidth]
        coefs = zeros(NF, 2*wavenumber+1)
        rngs = [Random.MersenneTwister(rngseed)]
        return new{NF}(drag, rngs, wavenumber, wavenumber_halfwidth, decor_timescale, strength, coefs, fnms)
    end
end

function SpeedyWeather.initialize!(forcing::MyForcing, model::AbstractModel)
    rng = forcing.rngs[1]
    for (i_n,n) in enumerate(forcing.wavenumber .+ (-forcing.wavenumber_halfwidth:forcing.wavenumber_halfwidth))
        forcing.coefs[i_n] = sqrt(
                          2*n*(n+1) * forcing.strength/ 
                          ((2*n+1) * model.time_stepping.Δt_sec * forcing.wavenumber_halfwidth * 2)
                         )
        for (i_m,m) in enumerate(0:n)
            U = rand(rng, model.spectral_grid.NF)
            forcing.fnms[i_n][i_m] = exp(1im * 2pi * U) #* forcing.coefs[i_n]
        end
    end
    return nothing
end

# ----------------------------------------------------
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

# Plotting functions
#

function main()
    #pert_wavenumber_mer, pert_wavenumber_zon = kpert, kpert
    todo = Dict{String,Bool}(
                             "dns" =>              1,
                            )

    (;
     NF,
     trunc, 
     nlayers,
     forcing_option,
     diffusion_timescale,
     drag_timescale,
     rngseed, 
     chunk_duration_dns,
     num_chunks_dns,
     init_time,
     dir_output_base,
     param_string, 
     dir_output,
     dir_output_data,
     dir_output_plots
    ) = get_dns_params()
    
    # ---------------- Constant shared configurations ------------------------------------
    spectral_grid = SpectralGrid(trunc=trunc, nlayers=nlayers, Grid=FullGaussianGrid, dealiasing=3)
    spectrans = SpectralTransform(spectral_grid)
    # ------------------- Baseline model (for postprocessing, too) ---------
    if forcing_option == "jetstream"
        orography = EarthOrography(spectral_grid)
        model = PrimitiveDryModel(
                                  spectral_grid,
                                  forcing = JetStreamForcing(spectral_grid),
                                  physics = false,
                                  orography = orography
                                 )
        # modify to make long-term stable
        model.horizontal_diffusion.power = 4
        model.horizontal_diffusion.time_scale = Second(14400/128)
    elseif forcing_option == "heldsuarez"
        orography = NoOrography(spectral_grid) #EarthOrography(spectral_grid)
        planet = Earth(NF; daily_cycle=false, axial_tilt=0, seasonal_cycle=false, )
        horizontal_diffusion = HyperDiffusion(spectral_grid; time_scale=Day(diffusion_timescale), time_scale_div=Day(diffusion_timescale), power=4)
        model_const_kwargs = (;
                              forcing = HeldSuarez(spectral_grid),
                              drag = LinearDrag(spectral_grid, time_scale=Day(drag_timescale)),
                              physics = false,
                              planet = planet, 
                              orography = orography,
                              horizontal_diffusion = horizontal_diffusion,
                             )
        sim_kwargs = (; time=DateTime(init_time.year, init_time.month, init_time.day))
                                 # spectral_grid,
                                 # forcing = HeldSuarez(spectral_grid),
                                 # drag = LinearDrag(spectral_grid, time_scale=Day(drag_timescale)),
                                 # physics = false,
                                 # planet = planet, 
                                 # orography = orography,
                                 # horizontal_diffusion = horizontal_diffusion,
                                 #)
    elseif forcing_option == "jablonowski"
        orography = ZonalRidge(spectral_grid)
        initial_conditions = InitialConditions(spectral_grid, PrimitiveDry) 
        model = PrimitiveDryModel(
                                  spectral_grid,
                                  ;
                                  orography = orography,
                                  initial_conditions = initial_conditions,
                                  physics = false,
                                 )
    end
    # ------------------------------------------------------
    
    # -------------------- DNS ----------------------------------
    if todo["dns"]

        run_another = true
        while run_another
            model,sim = configure_model(spectral_grid, model_const_kwargs, init_time, dir_output_data, chunk_duration_dns)
            run_another = (model.output.run_number <= num_chunks_dns)
            @infiltrate
            # ------ run the simulation ----------
            run_another && run!(sim, period=Day(chunk_duration_dns), output=true)
            # TODO wrte out a handy auxiliary metadata file that would allow  
            GC.gc()
        end
    end
    # -------------------------------------------------------------
end


main()
