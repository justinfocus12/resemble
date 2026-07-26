#module ModAlgEns


#export Ornt,
#       van_der_corput,
#       AbstractAlgoParams,
#       AbstractScorecard, 
#       get_timespan,
#       read_ensemble_scorecard,
#       write_ensemble,
#       enssize,
#       extend_ensemble!



using JLD2: jldopen
using Printf: @sprintf
import Random
using Infiltrator: @infiltrate

include("./utils.jl")
include("./ModPhys.jl")
include("./ModEns.jl")

# ------ For convenience ---------



# ------ Type definitions -------
abstract type AbstractAlgoParams end # things essential to the algorithm that don't depend on the physics 
abstract type AbstractScorecard{NFr<:Real} end  # progress of ensemble members etc 

function save_algo_state(ense::Ensemble, scrd::AbstractScorecard, rootdir::String)
    write_ensemble(ense, rootdir)
    write_scorecard(scrd, rootdir)
end

function load_algo_state(rootdir::String)
    ense = jldopen(joinpath(rootdir, "ensemble.jld2"), "r") do f
        return f["ense"] # TODO maybe serialize 
    end
    scrd = jldopen(joinpath(rootdir, "scorecard.jld2"), "r") do f
        return f["scrd"] # TODO maybe serialize 
    end
    return ense, scrd
end

function write_scorecard(scrd::AbstractScorecard, rootdir::String)
    jldopen(joinpath(rootdir, "scorecard.jld2"), "w") do f
        f["scrd"] = scrd # TODO maybe serialize 
    end
end





#end # module ModAlgEns
