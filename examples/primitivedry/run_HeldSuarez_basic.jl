using SpeedyWeather

spectral_grid = SpectralGrid(trunc = 31, nlayers = 8)

# construct model with only Held-Suarez forcing
model = PrimitiveDryModel(
    spectral_grid,

    # Held-Suarez forcing and drag
    forcing = HeldSuarez(spectral_grid),
    drag = LinearDrag(spectral_grid),

    # switch off other parameterizations, ocean, sea ice and land
    dynamics_only = true,

    # use Earth's orography
    orography = EarthOrography(spectral_grid)
)
@infiltrate

simulation = initialize!(model)
run!(simulation, period = Day(20))
