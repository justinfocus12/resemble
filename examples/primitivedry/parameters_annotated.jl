# jf notes on the correspondence between this and Held & Suarez, 1994. Eventually want to implement the settings in Gerber, Voronin, Polvani 2008.

model.spectral_grid  
SpectralGrid{Spectrum{...}, FullGaussianGrid{...}}
├ Number format: Float32
├ Spectral:      T21 LowerTriangularMatrix #jf T21, T42, or T85
├ Grid:          48-ring FullGaussianGrid, 4608 grid points
├ Resolution:    2.99°, 333km (at 6371km radius)
├ Vertical:      10-layer atmosphere
└ Architecture:  CPU using Array

model.architecture
CPU

model.dynamics
true

model.geometry
Geometry for SpectralGrid{Spectrum{...}, FullGaussianGrid{...}}
├ Number format: Float32
├ Spectral:      T21 LowerTriangularMatrix
├ Grid:          48-ring FullGaussianGrid, 4608 grid points
├ Resolution:    2.99°, 333km (at 6371km radius)
├ Vertical:      10-layer atmosphere
└ Architecture:  CPU using Array

model.planet
Earth{Float32} <: SpeedyWeather.AbstractPlanet
├ radius::Float32 = 6.371e6
├ rotation::Float32 = 7.29e-5
├ gravity::Float32 = 9.81
├ daily_cycle::Bool = true
├ length_of_day::Second = 86400 seconds
├ seasonal_cycle::Bool = true
├ length_of_year::Second = 31557600 seconds
├ equinox::DateTime = 2000-03-20T00:00:00
├ axial_tilt::Float32 = 23.4
└ solar_constant::Float32 = 1365.0

model.atmosphere
EarthDryAtmosphere{Float32} <: SpeedyWeather.AbstractDryAtmosphere
├ mol_mass_dry_air::Float32 = 28.9649
├ heat_capacity::Float32 = 1004.0
├ R_gas::Float32 = 8.3145
├ R_dry::Float32 = 287.05432
├ κ::Float32 = 0.2859107
├ stefan_boltzmann::Float32 = 5.67e-8
├ pressure_reference::Float32 = 100000.0
├ temperature_reference::Float32 = 288.0
├ dry_lapse_rate::Float32 = 0.0098
└ layer_thickness::Float32 = 8500.0

model.coriolis
Coriolis{Vector{Float32}} <: SpeedyWeather.AbstractCoriolis
└── arrays: f

model.geopotential
Geopotential{Vector{Float32}} <: SpeedyWeather.AbstractGeopotential
└── arrays: Δp_geopot_half, Δp_geopot_full

model.adiabatic_conversion
AdiabaticConversion{Vector{Float32}} <: SpeedyWeather.AbstractAdiabaticConversion
└── arrays: σ_lnp_A, σ_lnp_B

model.particle_advection
nothing

model.initial_conditions
InitialConditions{ZonalWind{Float32}, PressureOnOrography, JablonowskiTemperature{Float32}, ZeroInitially} <: SpeedyWeather.AbstractInitialConditions
├ vordiv::ZonalWind{Float32} = ZonalWind{Float32} <: SpeedyWeather.AbstractInitialConditions
├ η₀::Float32 = 0.252
├ u₀::Float32 = 35.0
├ perturb_lat::Float32 = 40.0
├ perturb_lon::Float32 = 20.0
├ perturb_uₚ::Float32 = 1.0
└ perturb_radius::Float32 = 0.1
├ pres::PressureOnOrography = PressureOnOrography <: SpeedyWeather.AbstractInitialConditions

├ temp::JablonowskiTemperature{Float32} = JablonowskiTemperature{Float32} <: SpeedyWeather.AbstractInitialConditions
├ η₀::Float32 = 0.252
├ σ_tropopause::Float32 = 0.2
├ u₀::Float32 = 35.0
├ ΔT::Float32 = 0.0
└ Tmin::Float32 = 200.0
└ humid::ZeroInitially = ZeroInitially <: SpeedyWeather.AbstractInitialConditions


model.forcing
HeldSuarez{Float32, Vector{Float32}, Matrix{Float32}} <: SpeedyWeather.AbstractForcing
├ σb::Float32 = 0.7
├ relax_time_slow::Second = 3456000 seconds
├ relax_time_fast::Second = 345600 seconds
├ Tmin::Float32 = 200.0
├ Tmax::Float32 = 315.0
├ ΔTy::Float32 = 60.0
├ Δθz::Float32 = 10.0
└── arrays: logσ, temp_relax_freq, temp_equil_a, temp_equil_b

model.drag
SpeedLimitDrag{Float32} <: SpeedyWeather.AbstractDrag
├ drag::Float32 = 4.0e-7
└ speed_limit::Float32 = 80.0

model.random_process
nothing

model.tracers
Dict{Symbol, Tracer}()

model.orography
NoOrography{Float32, Field{Float32, 1, Vector{Float32}, FullGaussianGrid{CPU{KernelAbstractions.CPU}, Vector{UnitRange{Int64}}, Vector{Int64}}}, LowerTriangularMatrix{ComplexF32, Vector{ComplexF32}, Spectrum{CPU{KernelAbstractions.CPU}, Vector{UnitRange{Int64}}, Vector{Int64}}}} <: SpeedyWeather.AbstractOrography
└── arrays: orography, surface_geopotential

model.land_sea_mask
EarthLandSeaMask{Float32, Field{Float32, 1, Vector{Float32}, FullGaussianGrid{CPU{KernelAbstractions.CPU}, Vector{UnitRange{Int64}}, Vector{Int64}}}} <: AbstractLandSeaMask
├ path::String = SpeedyWeather.jl/input_data
├ file::String = land-sea_mask.nc
├ file_Grid::UnionAll = FullClenshawGrid
├ quantization::Float64 = 0.01
└── arrays: mask

model.ocean
SlabOcean{Float32} <: AbstractOcean
├ specific_heat_capacity::Float32 = 4184.0
├ mixed_layer_depth::Float32 = 50.0
├ density::Float32 = 1000.0
├ mask::Bool = true
├ land_temperature::Float32 = 283.0
└ heat_capacity_mixed_layer::Float32 = 2.092e8

model.sea_ice
ThermodynamicSeaIce{Float32} <: SpeedyWeather.AbstractSeaIce
├ temp_freeze::Float32 = 271.35
├ melt_rate::Float32 = 1.0e-6
└ freeze_rate::Float32 = 0.1

model.land
DryLandModel <: SpeedyWeather.AbstractDryLand
├ spectral_grid: SpectralGrid{CPU{KernelAbstractions.CPU}, Spectrum{CPU{KernelAbstractions.CPU}, Vector{UnitRange{Int64}}, Vector{Int64}}, FullGaussianGrid{CPU{KernelAbstractions.CPU}, Vector{UnitRange{Int64}}, Vector{Int64}}}
├ geometry: LandGeometry{Vector{Float32}}
├ thermodynamics: LandThermodynamics{Float32}
└ temperature: LandBucketTemperature{Float32}

model.solar_zenith
SolarZenith{Float32, SpeedyWeather.SinSolarDeclination{Earth{Float32}}} <: AbstractZenith
├ length_of_day::Second = 86400 seconds
├ length_of_year::Second = 31557600 seconds
├ equation_of_time::Bool = true
├ seasonal_cycle::Bool = true
├ solar_declination::SpeedyWeather.SinSolarDeclination{Earth{Float32}} = SpeedyWeather.SinSolarDeclination{Earth{Float32}} <: AbstractSolarDeclination
└ planet::Earth{Float32} = Earth{Float32} <: SpeedyWeather.AbstractPlanet
├ radius::Float32 = 6.371e6
├ rotation::Float32 = 7.29e-5
├ gravity::Float32 = 9.81
├ daily_cycle::Bool = true
├ length_of_day::Second = 86400 seconds
├ seasonal_cycle::Bool = true
├ length_of_year::Second = 31557600 seconds
├ equinox::DateTime = 2000-03-20T00:00:00
├ axial_tilt::Float32 = 23.4
└ solar_constant::Float32 = 1365.0
├ time_correction::SpeedyWeather.SolarTimeCorrection{Float32} = SpeedyWeather.SolarTimeCorrection{Float32} <: AbstractSolarTimeCorrection
├ a::Float32 = 0.004297
├ s1::Float32 = -1.837877
├ c1::Float32 = 0.107029
├ s2::Float32 = -2.340475
└ c2::Float32 = -0.837378
└ initial_time::Base.RefValue{DateTime} = Base.RefValue{DateTime}(DateTime("2020-01-01T00:00:00"))

model.albedo
OceanLandAlbedo <: SpeedyWeather.AbstractAlbedo
├ ocean: OceanSeaIceAlbedo{Float32}
└ land: LandSnowAlbedo{Float32, SaturatingSnowCover}

model.physics
false

model.boundary_layer_drag
BulkRichardsonDrag{Float32} <: SpeedyWeather.AbstractBoundaryLayer
├ von_Karman::Float32 = 0.4
├ roughness_length_land::Float32 = 0.5
├ roughness_length_ocean::Float32 = 0.0001
├ critical_Richardson::Float32 = 10.0
└ drag_min::Float32 = 1.0e-5

model.vertical_diffusion
BulkRichardsonDiffusion{Float32, Vector{Float32}} <: SpeedyWeather.AbstractVerticalDiffusion
├ von_Karman::Float32 = 0.4
├ roughness_length::Float32 = 3.21e-5
├ critical_Richardson::Float32 = 10.0
├ surface_layer_fraction::Float32 = 0.1
├ diffuse_static_energy::Bool = true
├ diffuse_momentum::Bool = true
├ diffuse_humidity::Bool = true
└── arrays: ∇²_above, ∇²_below

model.surface_condition
SurfaceCondition{Float32} <: SpeedyWeather.AbstractSurfaceCondition
├ wind_slowdown::Float32 = 0.95
└ gust_speed::Float32 = 5.0

model.surface_momentum_flux
SurfaceMomentumFlux{Float32} <: SpeedyWeather.AbstractSurfaceMomentumFlux
├ wind_slowdown::Float32 = 0.95
├ use_boundary_layer_drag::Bool = true
├ drag_ocean::Float32 = 0.0018
└ drag_land::Float32 = 0.0024

model.surface_heat_flux
SurfaceHeatFlux{SurfaceOceanHeatFlux{Float32}, SurfaceLandHeatFlux{Float32}} <: SpeedyWeather.AbstractSurfaceHeatFlux
├ ocean::SurfaceOceanHeatFlux{Float32} = SurfaceOceanHeatFlux{Float32} <: SpeedyWeather.AbstractSurfaceHeatFlux
├ use_boundary_layer_drag::Bool = true
├ drag::Float32 = 0.0009
└ sea_ice_insulation::Float32 = 0.01
└ land::SurfaceLandHeatFlux{Float32} = SurfaceLandHeatFlux{Float32} <: SpeedyWeather.AbstractSurfaceHeatFlux
├ use_boundary_layer_drag::Bool = true
├ drag::Float32 = 0.0012
└ snow_insulation_depth::Float32 = 0.05

model.convection
BettsMillerDryConvection{Float32} <: SpeedyWeather.AbstractConvection
└ time_scale::Second = 14400 seconds

model.shortwave_radiation
TransparentShortwave <: SpeedyWeather.AbstractShortwave


model.longwave_radiation
OneBandLongwave <: AbstractLongwave
├ transmissivity: TransparentLongwaveTransmissivity
└ radiative_transfer: OneBandLongwaveRadiativeTransfer{Float32}

model.stochastic_physics
nothing

model.custom_parameterization
nothing

model.time_stepping
Leapfrog{Float32} <: SpeedyWeather.AbstractTimeStepper
├ trunc::Int64 = 21
├ nsteps::Int64 = 2
├ Δt_at_T31::Second = 2400 seconds
├ adjust_with_output::Bool = true
├ start_with_euler::Bool = true
├ continue_with_leapfrog::Bool = true
├ first_step_euler::Bool = true
├ robert_filter::Float32 = 0.1
├ williams_filter::Float32 = 0.53
├ radius::Float32 = 6.371e6
├ Δt_millisec::Millisecond = 3600000 milliseconds
├ Δt_sec::Float32 = 3600.0
└ Δt::Float32 = 0.0005650604

model.spectral_transform
SpectralTransform{Float32, CPU{KernelAbstractions.CPU}}:
├ Spectral:     T21, 23x22 LowerTriangularMatrix{Complex{Float32}}
├ Grid:         Field{Float32}, 48-ring FullGaussianGrid
├ Truncation:   dealiasing = 3.36 (cubic)
├ Legendre:     Polynomials 31.78 KB, shortcut: linear
├ Architecture: CPU
└ Memory:       for 10 layers (196.11 KB)

model.implicit
ImplicitPrimitiveEquation{Float32, Vector{Float32}, Matrix{Float32}, Array{Float32, 3}} <: SpeedyWeather.AbstractImplicit
├ trunc::Int64 = 21
├ nlayers::Int64 = 10
├ α::Float32 = 1.0
├ reinitialize::Bool = true
├ initialized::Bool = false
├ ξ::Base.RefValue{Float32} = Base.RefValue{Float32}(0.0f0)
└── arrays: temp_profile, R, U, L, W, L0, L1, L2, L3, L4, S, S⁻¹

model.horizontal_diffusion
HyperDiffusion{Float32, Matrix{Float32}} <: SpeedyWeather.AbstractHorizontalDiffusion
├ trunc::Int64 = 21
├ nlayers::Int64 = 10
├ power::Float32 = 4.0
├ time_scale::Second = 14400 seconds
├ time_scale_div::Second = 3600 seconds
├ resolution_scaling::Float32 = 1.0
├ power_stratosphere::Float32 = 2.0
├ tapering_σ::Float32 = 0.2
└── arrays: expl, impl, expl_div, impl_div

model.vertical_advection
CenteredVerticalAdvection{Float32, 1}()

model.output
NetCDFOutput{Field{Float32, 1, Vector{Float32}, FullGaussianGrid{CPU{KernelAbstractions.CPU}, Vector{UnitRange{Int64}}, Vector{Int64}}}}
├ status: active
├ write restart file: true (if active)
├ interpolator: AnvilInterpolator{Float32, GridGeometry{FullGaussianGrid{CPU{KernelAbstractions.CPU}, Vector{UnitRange{Int64}}, Vector{Int64}}, Vector{Float32}, Vector{Int64}, Vector{UnitRange{Int64}}}, AnvilLocator{Vector{Float32}, Vector{Int64}}}
├ path: /net/scratch/jfinkel/resemble/primitivedry/2026-04-21/1/heldsuarez/T21L10/runs/mem_0001/output.nc (overwrite=true)
├ frequency: 21600 seconds
└┐ variables:
 ├ v: meridional wind [m/s]
 ├ temp: temperature [degC]
 ├ u: zonal wind [m/s]
 ├ mslp: mean sea-level pressure [hPa]
 └ vor: relative vorticity [s^-1]

model.callbacks
Dict{Symbol, SpeedyWeather.AbstractCallback}(:restart_file => RestartFile <: AbstractCallback
├ filename::String = restart.jld2
├ path::String = 
├ compress::Bool = true
├ write_only_with_output::Bool = true
└ pkg_version::VersionNumber = 0.18.1, :progress_txt => ProgressTxt <: AbstractCallback
├ path::String = 
├ filename::String = progress.txt
├ write_only_with_output::Bool = true
├ every_n_percent::Int64 = 5
└ file::IOStream = IOStream(<file /net/scratch/jfinkel/resemble/primitivedry/2026-04-21/1/heldsuarez/T21L10/runs/mem_0001/progress.txt>), :parameters_txt => ParametersTxt <: AbstractCallback
├ path::String = 
├ filename::String = parameters.txt
└ write_only_with_output::Bool = true)

model.feedback
Feedback <: AbstractFeedback
├ verbose::Bool = true
├ debug::Bool = true
├ description::String = 
├ progress_bar_length::Int64 = 20
├ showspeed::Bool = true
├ feedback_dt::Float32 = 0.1
├ show_time::Bool = true
├ show_umax::Bool = true
├ show_temperature_range::Bool = true
├ progress_meter::ProgressMeter.Progress = ProgressMeter.Progress <: ProgressMeter.AbstractProgress
├ n::Int64 = 1
├ start::Int64 = 0
├ barlen::Nothing = nothing
├ barglyphs::ProgressMeter.BarGlyphs = ProgressMeter.BarGlyphs('|', '█', ['▏', '▎', '▍', '▌', '▋', '▊', '▉'], ' ', '|')
└ core::ProgressMeter.ProgressCore = ProgressMeter.ProgressCore(:green, "Progress: ", 0.1, true, 0, Base.TTY(RawFD(17) open, 0 bytes waiting), false, 1, 0, ReentrantLock(), 0, 1, false, 0, 1, 1.776778948376418e9, 1.776778948376418e9, 1.776778948376418e9)
└ nans_detected::Bool = false

model.model_parameters
(:architecture, :time_stepping, :orography, :geopotential, :atmosphere, :planet, :geometry, :land_sea_mask)

model.parameterizations
(:vertical_diffusion, :convection, :albedo, :shortwave_radiation, :longwave_radiation, :boundary_layer_drag, :surface_condition, :surface_momentum_flux, :surface_heat_flux, :stochastic_physics)

model.extra_parameterizations
(:solar_zenith, :land, :ocean, :sea_ice)

model.params
Val{(:vertical_diffusion, :convection, :albedo, :shortwave_radiation, :longwave_radiation, :boundary_layer_drag, :surface_condition, :surface_momentum_flux, :surface_heat_flux, :stochastic_physics)}()

