using Printf: @sprintf

function get_dns_params()
    NF = Float32
    # ------------ Adjustable parameters ----------------
    # Regarding physics; below are non-dimensionalized
    forcing_option = "heldsuarez" # options are heldsuarez, jablonowski
    trunc = 42
    nlayers = 8
    rngseed = 387
    # Regarding ensemble
    duration_dns = 720
    init_time = (; year=2020, month=1, day=1)

    # ------------------------------------ end Adjustable parameters ---

    # ----------- Directories -----------
    dir_output_base = joinpath(
                               "/net/scratch/jfinkel/resemble/primitivedry",
                               "2026-04-20/7/$(forcing_option)"
                              )
    param_string = @sprintf("T%d", trunc)
    dir_output = joinpath(
                          dir_output_base, 
                          replace(param_string, "."=>"p"),
                         )
    dir_output_data = joinpath(dir_output, "runs")
    dir_output_plots = joinpath(dir_output, "plots")
    mkpath.([dir_output_base,dir_output_data,dir_output_plots])
    # -------------------------------------- end Directories --------------
    return (;
            NF,
            trunc, 
            nlayers,
            forcing_option,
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
