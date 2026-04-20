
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


function configure_model_output!(output::NetCDFOutput, dir_output_data::String, run_number::Int64)
    output.output_dt = Second(6 * 3600)
    output.overwrite = true
    output.path = dir_output_data
    output.run_prefix = "mem"
    output.run_number = run_number
    return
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
     NF,
     trunc, 
     nlayers,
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
    spectral_grid = SpectralGrid(trunc=trunc, nlayers=nlayers)
    spectrans = SpectralTransform(spectral_grid)
    # ------------------- Baseline model (for postprocessing, too) ---------
    #
    model = PrimitiveDryModel(;
                              spectral_grid, 
                              forcing = HeldSuarez(spectral_grid),
                              drag = LinearDrag(spectral_grid),
                              physics = false,
                              orography = EarthOrography(spectral_grid)
                             )
    configure_model_output!(model.output, dir_output_data, 1)
    
    # -------------------- DNS ----------------------------------
    if todo["dns"]
        sim = initialize!(model; time=DateTime(init_time.year, init_time.month, init_time.day))
        # ------ run the simulation ----------
        run!(sim, period=Day(duration_dns), output=true)
        # -------------------------------------
    end
    # -------------------------------------------------------------
end


main()
