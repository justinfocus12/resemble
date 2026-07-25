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

include("./ModPhys.jl")
include("./ModEns.jl")

# ------ For convenience ---------

# ------ Statistics and probability --------
function van_der_corput(NF::Type{<:Real}, N)
    # Generate the first N points of the van der corput sequence 
    max_bit_length = floor(Int, 1+log2(N))
    xs = zeros(NF, N)
    n = 1
    for bit_length = 1:max_bit_length
        for k = 1:(2^(bit_length-1))
            if n <= N
                xs[n] = (2*k-1)/(2^bit_length)
            end
            n += 1
        end
    end
    return xs
end


# ------ Type definitions -------
abstract type AbstractAlgoParams end # things essential to the algorithm that don't depend on the physics 
abstract type AbstractScorecard{NFr<:Real} end  # progress of ensemble members etc 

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

# -------- MiniBranch algorithm --------
struct MiniBranchParams <: AbstractAlgoParams
    sime_init::Int64
    Nsnap_trunk::Int64
    Nsnap_branch::Int64
    Nbranch::Ref{Int64}
end

struct MiniBranchScorecard{NFr} <: AbstractScorecard{NFr}
    intensities::Vector{Vector{NFr}} # function of time ("intensity", e.g., rainfall per day)
    severities::Vector{NFr} # scalar scores that are computable from Roft alone (e.g., peak value or time average) 
    function MiniBranchScorecard(NFr::Type{<:Real})
        intensities = Vector{Vector{NFr}}([])
        severities = Vector{NFr}([])
        return new{NFr}(intensities, severities)
    end
end

function severity_from_intensity(intensity)
    # if this depends on additional parameters of the specific application, capture those dependencies from the local scope 
    return error("must implement this function")
end


function initialize_algorithm(alpm::MiniBranchParams, phpm::AbstractPhysicsParams{NFr}) where NFr<:Real
    ense = Ensemble()
    scrd = MiniBranchScorecard{NFr}(NFr)
end


#end # module ModAlgEns
