using Printf: @sprintf

function get_dns_params()
    NF = Float32
    # ------------ Adjustable parameters ----------------
    # Regarding physics; below are non-dimensionalized
    forcing_option = "heldsuarez" # options are heldsuarez, jablonowski
    trunc = 21
    nlayers = 10
    rngseed = 387
    diffusion_timescale = 0.1 # days (0.1, 1)
    drag_timescale =      1.0 # days (100,1000)
    # Regarding ensemble
    chunk_duration_dns = 200
    num_chunks_dns = 116
    init_time = (; year=2020, month=1, day=1)

    # ------------------------------------ end Adjustable parameters ---

    # ----------- Directories -----------
    dir_output_base = joinpath(
                               "/net/scratch/jfinkel/resemble/primitivedry",
                               "2026-04-24/2/$(forcing_option)"
                              )
    param_string = @sprintf("T%dL%d_diff%.0e_drag%.0e", trunc,nlayers,diffusion_timescale,drag_timescale)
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
           )
end
