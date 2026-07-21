#module ModAlgEns

export Ornt,
       van_der_corput,
       AbstractAlgoParams,
       AbstractMemberFDIC,
       AbstractScorecard, 
       AbstractPhysicsParams,
       EnsembleMember,
       Ensemble,
       get_timespan,
       read_ensemble_scores,
       write_ensemble,
       enssize,
       extend_ensemble!



using JLD2: jldopen
import Graphs
using Printf: @sprintf
import Random
using Infiltrator: @infiltrate



# ------ For convenience ---------
const Ornt{T}=Union{T,Nothing}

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


# ------ Abstract definitions -------
abstract type AbstractAlgoParams end
abstract type AbstractMemberFDIC end # forcing, directories, and initial condition
abstract type AbstractScorecard end # performance
abstract type AbstractPhysicsParams end # the underlying simulation 

function get_timespan(fdic::AbstractMemberFDIC)
    return error("Every subtype of AbstractMemberFDIC needs a function get_timespan to return Duration and Initial Conditions. This rule applies to fdic, which is of type $(typeof(fdic)).")
end

struct EnsembleMember
    # Timing doesn't have to correlate with numerical timestep or physical time units 
    snap_init::Int64
    Nsnap::Int64 # how many time intervals are in this trajectory segment
    fdic::AbstractMemberFDIC 
end

struct Ensemble
    rootdir::String
    memlist::Vector{EnsembleMember}
    famtree::Graphs.DiGraph
    function Ensemble(rootdir::String) 
        memlist = Vector{EnsembleMember}([])
        famtree = Graphs.SimpleDiGraph(0)
        return new(rootdir, memlist, famtree)
    end
end

function read_ensemble_scores(rootdir::String)
    ens = jldopen(joinpath(rootdir, "ensemble.jld2"), "r") do f
        return f["ens"] # TODO maybe serialize 
    end
    scores = jldopen(joinpath(rootdir, "scorecard.jld2"), "r") do f
        return f["scores"] # TODO maybe serialize 
    end
    return ens, scores
end

function write_ensemble(ens::Ensemble, rootdir::String)
    jldopen(joinpath(rootdir, "ensemble.jld2"), "w") do f
        f["ens"] = ens # TODO maybe serialize 
    end
end

function enssize(ens::Ensemble); return length(ens.memlist); end # overloads the size method

function extend_ensemble!(ens::Ensemble, scores::AbstractScorecard, algpar::AbstractAlgoParams, physpar::AbstractPhysicsParams)
    return error("Every subtype of Ensemble needs a function extend_ensemble!")
end

function write_scorecard(scores::AbstractScorecard, rootdir::String)
    jldopen(joinpath(rootdir, "scorecard.jld2"), "w") do f
        f["scores"] = scores # TODO maybe serialize 
    end
end
# ------- for the DS "algorithm" ----------------


#end # module ModAlgEns
