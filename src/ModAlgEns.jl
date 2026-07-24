#module ModAlgEns

export Ornt,
       van_der_corput,
       AbstractAlgoParams,
       AbstractMemberFDIC,
       AbstractScorecard, 
       AbstractPhysicsParams,
       AbstractPerturbation,
       EnsembleMember,
       Ensemble,
       get_timespan,
       read_ensemble_scorecard,
       write_ensemble,
       enssize,
       extend_ensemble!



using JLD2: jldopen
import Graphs
using Printf: @sprintf
import Random
using Infiltrator: @infiltrate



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


# ------ Abstract definitions -------
abstract type AbstractPhysicsParams end # the underlying simulation 
abstract type AbstractMemberFDIC end # files, duration, and initial condition
abstract type AbstractAlgoParams end # things essential to the algorithm that don't depend on the physics 
abstract type AbstractScorecard end  # progress of ensemble members etc 
abstract type AbstractPerturbation end 

function build_fdic_from_ancestor(fdic_anc::AbstractMemberFDIC, split_sime::Int64, phpm::AbstractPhysicsParams)
    return error("Need a function to clone an ancestor")
end

function build_null_perturbation(phpm::AbstractPhysicsParams)
    return error("Need a way to non-perturb")
end
function build_perturbation(scrd::AbstractScorecard, alpm::AbstractAlgoParams, phpm::AbstractPhysicsParams)
    return error("Need a way to build perturbations depending on algorithm state")
end
function perturb_fdic!(fdic::AbstractMemberFDIC, pert::AbstractPerturbation)
    return error("Need a function to perturb the forcing or initial conditions")
end


struct EnsembleMember
    # Timing doesn't have to correlate with numerical timestep or physical time units 
    fdic::AbstractMemberFDIC 
    # Although FDIC typically has the timespan as attributes of its own, there are some algorithms that call for stopping the simulation upon crossing some threshold, which means the final time might not be known in advance and so can't go into FDIC. The sime_init and Nsnap fields of EnsembleMember should be created only after the integration is finished. 
    sime_init::Int64
    Nsnap::Int64 # how many time intervals are in this trajectory segment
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

function add_member!(ense::Ensemble, memb::EnsembleMember; parent::Ornt{Int64}=nothing)
    Nmem = enssize(ense)
    add_vertex!(ense.famtree, Nmem+1)
    if !isnothing(parent)
        add_edge!(ense.famtree, parent, Nmem+1)
    end
    push!(ense.memlist, memb)
end

function read_ensemble_scorecard(rootdir::String)
    ense = jldopen(joinpath(rootdir, "ensemble.jld2"), "r") do f
        return f["ense"] # TODO maybe serialize 
    end
    scrd = jldopen(joinpath(rootdir, "scorecard.jld2"), "r") do f
        return f["scrd"] # TODO maybe serialize 
    end
    return ense, scrd
end

function write_ensemble(ense::Ensemble, rootdir::String)
    jldopen(joinpath(rootdir, "ensemble.jld2"), "w") do f
        f["ense"] = ense # TODO maybe serialize 
    end
end

function enssize(ense::Ensemble); return length(ense.memlist); end # overloads the size method

function extend_ensemble!(ense::Ensemble, scrd::AbstractScorecard, alpa::AbstractAlgoParams, phpa::AbstractPhysicsParams)
    return error("Every subtype of Ensemble needs a function extend_ensemble!")
end

function integrate(phpm::AbstractPhysicsParams, fdic::AbstractMemberFDIC)
    return error("Need an integrate function")
end

function timestep() # TODO; how prescriptive to be ... 

function write_scorecard(scrd::AbstractScorecard, rootdir::String)
    jldopen(joinpath(rootdir, "scorecard.jld2"), "w") do f
        f["scrd"] = scrd # TODO maybe serialize 
    end
end
# ------- for the DS "algorithm" ----------------


#end # module ModAlgEns
