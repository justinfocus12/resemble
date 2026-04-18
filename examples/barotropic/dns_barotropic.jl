
# Attempt to reproduce the results of Williams 1978
using SpeedyWeather, RingGrids, SpeedyTransforms, UnicodePlots, LowerTriangularArrays
import NCDatasets as NC
using JLD2: jldopen
using Printf: @sprintf
import Random
using Infiltrator: @infiltrate

include("dns_config.jl")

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

function transform_gridded_data(f::Array, lons::Vector, lats::Vector, trunc::Integer)
    grid = spectral_grid(trunc, nlayers=1)
    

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
    enstrophy_L2 = get_L2_norm(progn.vor[:,:,lf], layer)
    # Drag
    diagn.tendencies.vor_tend .= (diagn.tendencies.vor_tend .- forcing.drag .* progn.vor[:,:,1])./(1 + 2 * forcing.drag * model.time_stepping.Δt_sec)
    # Forcing parameters 
    rng = forcing.rngs[1]
    memory_coef = exp(-model.time_stepping.Δt_sec / forcing.decor_timescale) # decor small, memory coef ~ exp(-inf) = 0
    for (i_n,n) in enumerate(forcing.wavenumber .+ (-forcing.wavenumber_halfwidth:forcing.wavenumber_halfwidth))
        for (i_m,m) in enumerate(0:n)
            U = rand(rng, model.spectral_grid.NF)
            forcing.fnms[i_n][i_m] = memory_coef * forcing.fnms[i_n][i_m] + sqrt(1-memory_coef^2) * exp(1im * 2pi * U) #* forcing.coefs[i_n] 
            diagn.tendencies.vor_tend[n+1,m+1,layer] += forcing.strength * forcing.fnms[i_n][i_m]
        end
    end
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
    
    # ---------------- Constant shared configurations ------------------------------------
    spectral_grid = SpectralGrid(trunc=trunc, nlayers=1)
    spectrans = SpectralTransform(spectral_grid)
    grid_disp = FullClenshawGrid(48) # for display purposes only 
    londs_disp,latds_disp = get_londlatds(grid_disp)
    forcing = MyForcing(drag, rngseed, forcing_wavenumber, forcing_wavenumber_halfwidth, forcing_decor_timescale*TIMESCALE, forcing_strength)
    #coriolis = Coriolis(spectral_grid; f=(2 * 2pi/(24*3600)) .* sin.(get_lat(spectral_grid.grid)))
    # --------------------------------------- end Constant shared configurations ---------

    #
    # ------------------- Baseline model (for postprocessing, too) ---------
    #
    model = BarotropicModel(;
                              spectral_grid = spectral_grid, 
                              planet = Earth(spectral_grid, rotation=2pi/(24*60*60)),
                              initial_conditions = ZeroInitially(),
                              forcing = forcing,
                              horizontal_diffusion = HyperDiffusion(spectral_grid; power=8, time_scale=horz_diff_timescale*TIMESCALE),
                             )
    configure_model_output!(model.output, dir_output_data, 1)
    
    # -------------------- DNS ----------------------------------
    if todo["dns"]
        sim = initialize!(model; time=init_time)
        for n_init = 1:trunc
            for m_init = 1:n_init
                for lf = 1:2
                    sim.prognostic_variables.vor[n_init+1,m_init+1,1,lf] = 0.1 * 1/TIMESCALE * exp((2pi*1im) * rand(Float32))
                end
            end
        end
        # ------ run the simulation ----------
        run!(sim, period=Second(duration_dns*TIMESCALE*2pi), output=true)
        # -------------------------------------
    end
    # -------------------------------------------------------------
end


main()
