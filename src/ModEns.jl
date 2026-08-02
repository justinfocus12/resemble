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

# -------- Graphs utilities ----------------
function num_whorls_recursive(gg::Graphs.DiGraph, v::Int64)
    d = 0
    ancestors = Graphs.inneighbors(gg, v)
    if isempty(ancestors)
        return d
    end
    return 1 + num_whorls_recursive(gg, ancestors[1])
end
function num_whorls(gg::Graphs.DiGraph, node::Int64)
    d = 0
    ancestors = Graphs.inneighbors(gg, node)
    while length(ancestors) > 0
        d += 1
        ancestors = Graphs.inneighbors(gg,ancestors[1])
    end
    return d
end

function num_whorls(gg::Graphs.DiGraph)
    (Graphs.nv(gg) == 0) && error("Ill-defined depth for empty graph")
    ancestor = 1
    nw = 0
    descendants = Graphs.outneighbors(gg, ancestor)
    while !isempty(descendants)
        nw += 1
        descendants = Graphs.outneighbors(gg, descendants[1])
    end
    return nw
end

function whorl_widths(gg::Graphs.DiGraph)
    (Graphs.nv(gg) == 0) && error("Ill-defined depth for empty graph")
    ancestor = 1
    widths = Vector{Int64}([])
    descendants = Graphs.outneighbors(gg, ancestor)
    while !isempty(descendants)
        push!(widths, length(descendants))
        descendants = Graphs.outneighbors(gg, descendants[1])
    end
    return widths
end


function branch_sibrank(gg::Graphs.DiGraph, v::Int64)
    siblings = Graphs.outneighbors(gg, Graphs.inneighbors(gg,v)[1])
    c = sum(<=(v), siblings)
    return c
end

function index_from_address(gg::Graphs.DiGraph, whorl::Int64, sibrank::Int64)
    ancestor = 1 # trunk
    (whorl==0) && (@assert sibrank==1) && (return 1)
    for wh = 1:whorl
        descendants = Graphs.outneighbors(gg, ancestor)
        ancestor = descendants[1] # need to ensure the first child is unperturbed 
    end
    return descendants[sibrank]
end


