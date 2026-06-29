using Printf: @sprintf

function get_sim_params()
    # Both physical and constant-across-simulations parameters
    NF = Float32
    trunc = 21
    nlayers = 10
    diffusion_timescale = 0.1 # days (0.1, 1)
    drag_timescale =      1.0 # days (100,1000)
    return (;
            NF,
            trunc,
            nlayers,
            diffusion_timescale,
            drag_timescale
           )
end

function get_dns_params()
    (;
     NF,
     trunc,
     nlayers,
     diffusion_timescale,
     drag_timescale
    ) = get_sim_params()
    # Regarding ensemble
    rngseed = 387
    chunk_duration_dns_days = 360
    num_chunks_dns = 7
    init_time = (; year=2020, month=1, day=1)

    # ------------------------------------ end Adjustable parameters ---

    # ----------- Directories -----------
    dir_output_base = joinpath(
                               "/net/scratch/jfinkel/resemble/primitivedry",
                               "2026-06-26/1/heldsuarez"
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
    return EnsembleDNS(
                       init_year, init_month, init_day, 0,
                       map(s->joinpath(dir_output_base, s), ("","runs","plot"))...,
                       Random.MersenneTwister(rngseed), 
                       0, 4*chunk_dration_dns_days
                      )
end

function get_pbr_params()
    dir_output_base = joinpath(
                               "/net/scratch/jfinkel/resemble/primitivedry",
                               "2026-05-01/1/heldsuarez/pbr"
                              )
    dir_output = joinpath(
                          dir_output_base, 
                          replace(param_string, "."=>"p")
                         )
    dir_output_data = joinpath(dir_output, "runs")
    dir_output_plots = joinpath(dir_output, "plots")
    dns_params = get_dns_params()
    spinup_days = 200
    num_dns_chunks_spinup = ceil(Int, spinup_days / dns_params.chunk_duration_dns)
    @assert num_dns_chunks_spinup <= dns_params.num_chunks_dns
    init_cond_filename = joinpath(dns_params.dir_output_data, @sprintf("mem%04d", num_dns_chunks_spinup), "restart.jld2")
    inter_whorl_duration = 10.0 # days
    branch_duration = 12.0 
    num_branches_per_whorl = 2
    num_whorls = 4
    rngseed = 14594
    return (;
            init_cond_filename,
            inter_whorl_duration,
            branch_duration,
            num_branches_per_whorl,
            num_whorls,
            rngseed,
            dir_output_base,
            dir_output,
            dir_output_data,
            dir_output_plots
           )
end

