using JLD2: jldopen
using Printf: @sprintf
import Graphs
using Infiltrator: @infiltrate

#export EnsembleMember,
#       Ensemble,
#       AbstractMemberFDIC

abstract type AbstractMemberFDIC end # files, duration, and initial condition

struct EnsembleMember
    # Timing doesn't have to correlate with numerical timestep or physical time units 
    fdic::AbstractMemberFDIC 
    # Although FDIC typically has the timespan as attributes of its own, there are some algorithms that call for stopping the simulation upon crossing some threshold, which means the final time might not be known in advance and so can't go into FDIC. The sime_init and Nsnap fields of EnsembleMember should be created only after the integration is finished. 
    sime_init::Int64 # time is measured in "SI" units: snapshot index 
    Nsnap::Int64 # how many time intervals are in this trajectory segment
end

struct Ensemble
    memlist::Vector{EnsembleMember}
    famtree::Graphs.DiGraph
    function Ensemble() 
        memlist = Vector{EnsembleMember}([])
        famtree = Graphs.SimpleDiGraph(0)
        return new(memlist, famtree)
    end
end

function enssize(ense::Ensemble); return length(ense.memlist); end # overloads the size method

function add_member!(ense::Ensemble, memb::EnsembleMember; parent::Ornt{Int64}=nothing)
    Nmemb = enssize(ense)
    Graphs.add_vertex!(ense.famtree)
    if !isnothing(parent)
        Graphs.add_edge!(ense.famtree, parent, Nmemb+1)
    end
    push!(ense.memlist, memb)
end

function write_ensemble(ense::Ensemble, rootdir::String)
    jldopen(joinpath(rootdir, "ensemble.jld2"), "w") do f
        f["ense"] = ense # TODO maybe serialize 
    end
end
