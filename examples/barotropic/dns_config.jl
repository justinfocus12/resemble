using Printf: @sprintf

function get_dns_params()
    NF = Float32
    # ------------ Nondimensionalization ----------------
    TIMESCALE::NF = 3600 * 24 / (2*pi)
    LENGTHSCALE::NF = 6371e3
    # ------------ Adjustable parameters ----------------
    # Regarding physics; below are non-dimensionalized
    trunc = 63
    drag::NF = 0.0
    forcing_wavenumber = 31
    forcing_wavenumber_halfwidth = 2
    forcing_strength::NF = 0.0
    forcing_decor_timescale::NF = 1.0
    horz_diff_timescale::NF = pi  # in units of radians of rotation  
    horz_diff_power::Integer = 8
    rngseed = 387
    # Regarding ensemble
    duration_dns = 100
    init_time = (; year=2020, month=1, day=1)

    # ------------------------------------ end Adjustable parameters ---

    # ----------- Directories -----------
    dir_output_base = joinpath(
                               "/net/scratch/jfinkel/resemble/barotropic",
                               "2026-04-20/1"
                              )
    param_string = @sprintf("T%d_drag%.1e_difftsd%.1epow%d_forc%.1emem%.1e_wave%dpm%d", trunc, drag, horz_diff_timescale, horz_diff_power, forcing_strength, forcing_decor_timescale, forcing_wavenumber, forcing_wavenumber_halfwidth, )
    dir_output = joinpath(dir_output_base, 
                               replace(param_string, "."=>"p"),
                              )
    dir_output_data = joinpath(dir_output, "runs")
    dir_output_plots = joinpath(dir_output, "plots")
    mkpath.([dir_output_base,dir_output_data,dir_output_plots])
    # -------------------------------------- end Directories --------------
    return (;
            NF,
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
           )
end
